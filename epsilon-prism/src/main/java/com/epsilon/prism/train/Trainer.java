package com.epsilon.prism.train;

import ai.djl.Device;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.prism.inference.PolicyCheckpoint;
import com.epsilon.prism.train.learn.Learner;
import com.epsilon.prism.train.learn.Step;
import com.epsilon.prism.train.rank.GrpEnsemble;
import com.epsilon.prism.train.rank.RankFit;
import com.epsilon.prism.train.replay.ReplayBuffer;
import com.epsilon.prism.train.run.StateFile;
import com.epsilon.prism.train.run.TrainingRun;
import com.epsilon.prism.train.run.Worker;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import java.util.function.BooleanSupplier;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * 更新のプロセスの本体。届いた比較でネットワークを更新し、区切りごとに方策を公開する。
 *
 * <p>状態は、周期の終わりと一定の時間ごとに保存する。止めて同じ学習を始めると、最後に保存した所から続ける。
 */
final class Trainer implements AutoCloseable {

  private static final Logger log = LoggerFactory.getLogger(Trainer.class);

  /** 周期の途中で状態を保存する間隔。 */
  private static final Duration SAVING = Duration.ofMinutes(5);

  /** 比較が届くのを待つ間隔。 */
  private static final Duration POLL = Duration.ofMillis(5);

  /** 初めの短い区間に公開した方策のうち、残しておく数。 */
  private static final int KEPT = 8;

  private final TrainingRun run;
  private final TrainingSettings settings;
  private final Schedule schedule;
  private final ReplayBuffer buffer;
  private final Learner learner;
  private final BatchPlanner<Step> planner;

  /** 最後に公開した方策の番号。 */
  private int version;

  /** 最後に保存した状態の、方策の番号。 */
  private int saved;

  /** saved の方策が、保存した状態のためだけに残してあるか。 */
  private boolean outdated;

  private Schedule.Phase phase;

  /** 1 本のネットワークが読んだ行数。 */
  private long rows;

  /** 同じ GPU の自己対戦を休ませているか。 */
  private boolean holding;

  /** 前の公開から後に、入力の用意を待った時間（ナノ秒）と、前の公開の時刻と行数。 */
  private long waited;

  private long published = System.nanoTime();
  private long publishedRows;

  private volatile boolean closing;
  private Thread fitting;

  Trainer(Device device, TrainingRun run, TrainingSettings settings) throws IOException {
    this.run = run;
    this.settings = settings;
    schedule = new Schedule(settings.schedule(), settings.update().rows());
    learner =
        new Learner(
            device, settings.header(), settings.objective(), settings.update(), settings.seed());
    buffer =
        new ReplayBuffer(
            run.replay(),
            settings.replay(),
            settings.network().networks(),
            settings.variant().seats());
    planner = new BatchPlanner<>(buffer, schedule, settings, learner::encode);
  }

  /** 最後に保存した状態の、方策の番号。まだ何も保存していなければ −1。 */
  static int saved(TrainingRun run) throws IOException {
    if (Files.notExists(run.state())) return -1;
    var version = new int[1];
    StateFile.read(run.state(), in -> version[0] = in.readInt());
    return version[0];
  }

  /** stopping が真になるか、決めた行数を読み終えるまで学ぶ。戻る前に状態を保存する。 */
  void run(BooleanSupplier stopping) throws IOException, InterruptedException {
    open();
    log.info("Training from policy {} after {} rows", version, rows);
    // 引き継いだ見込みの続きから学ぶので、引き継いだ後に作る。
    var ranks = new RankFit(run, settings.variant(), settings.ranks(), settings.seed());
    fitting = Thread.ofPlatform().daemon().name("ranks").start(() -> fit(ranks));
    long last = System.nanoTime();
    boolean due = false;
    while (true) {
      boolean leaving = stopping.getAsBoolean() || schedule.finished(rows);
      due |= leaving || System.nanoTime() - last >= SAVING.toNanos();
      for (Path arrived : run.comparisons().arrived()) buffer.receive(arrived);
      if (planner.low() && buffer.total() >= settings.replay().first()) {
        balance();
        if (!due) planner.fill();
      }
      if (!planner.isEmpty()) {
        due |= step();
      } else if (due) {
        save();
        if (leaving) return;
        last = System.nanoTime();
        due = false;
      } else {
        Thread.sleep(POLL);
        waited += POLL.toNanos();
      }
    }
  }

  /** 保存した所から続ける。まだ何も保存していなければ、学ぶ前の方策を公開する。 */
  private void open() throws IOException {
    Files.deleteIfExists(run.hold());
    if (Files.exists(run.state())) {
      StateFile.read(run.state(), this::restore);
      saved = version;
      // 終わりの行数を、もう読んだ所まで短くして続けた時は、まだ公開していない分をここで公開する。
      if (schedule.finished(rows) && rows > phase.start()) advance();
    } else {
      if (settings.start() != null) inherit(new TrainingRun(settings.start()));
      phase = schedule.next(version, rows);
      publish();
      save();
    }
    publishedRows = rows;
  }

  /** ほかの学習の重み・最適化の状態・方策の番号・読んだ行数と、最新の局末の見込みを引き継ぐ。集めた比較は引き継がない。 */
  private void inherit(TrainingRun other) throws IOException {
    StateFile.read(other.state(), this::restoreNetworks);
    buffer.begin(rows);
    int latest = other.ranks().latest();
    if (latest >= 0 && run.ranks().latest() < 0) {
      GrpEnsemble models = GrpEnsemble.read(other.ranks().path(latest), settings.variant());
      run.ranks().publish(0, models::write);
    }
  }

  private void save() throws IOException {
    StateFile.write(
        run.state(),
        out -> {
          saveNetworks(out);
          planner.save(out);
        });
    buffer.discardSpent();
    DurableFiles.write(
        run.directory().state(), new TrainingProgress(version + 1, rows, learner.steps()));
    if (outdated) run.snapshots().delete(saved);
    outdated = false;
    saved = version;
  }

  private void restore(DataInput in) throws IOException {
    restoreNetworks(in);
    planner.restore(in);
  }

  /** 別の学習が引き継ぐ時は、状態のここまでを読む。 */
  private void saveNetworks(DataOutput out) throws IOException {
    out.writeInt(version);
    out.writeLong(phase.start());
    out.writeLong(rows);
    learner.save(out);
  }

  private void restoreNetworks(DataInput in) throws IOException {
    version = in.readInt();
    phase = schedule.next(version, in.readLong());
    rows = in.readLong();
    learner.restore(in);
  }

  /** 手持ちが足りている間は、更新と同じ GPU の自己対戦を休ませる。 */
  private void balance() throws IOException {
    int count = BatchPlanner.BLOCK * settings.update().rows();
    long backlog = Math.max(settings.replay().backlog(), count - 1);
    boolean enough = buffer.available(count, backlog + 1) > backlog;
    if (enough == holding) return;
    if (enough) Files.writeString(run.hold(), "");
    else Files.deleteIfExists(run.hold());
    holding = enough;
  }

  /**
   * 用意した入力で 1 歩進める。区間の終わりなら、方策を公開して次の区間に入る。
   *
   * @return 周期が終わったか
   */
  private boolean step() throws IOException {
    long start = System.nanoTime();
    List<Step> inputs = planner.take();
    waited += System.nanoTime() - start;
    rows += settings.update().rows();
    learner.step(inputs, schedule.scale(phase, rows), phase.falls(rows));
    if (rows < phase.end()) return false;
    boolean cycle = phase.cycle();
    advance();
    report();
    return cycle;
  }

  /** 古い方策を消す。続きから始めた時に自己対戦が読む、最後に保存した物だけは、次の保存まで残す。 */
  private void discard(int old) throws IOException {
    if (old == saved) outdated = true;
    else run.snapshots().delete(old);
  }

  /** ここまでに学んだ重みを次の番号で公開し、次の区間に入る。初めの短い区間の終わりなら、古い方策を消す。 */
  private void advance() throws IOException {
    boolean cycle = phase.cycle();
    version++;
    phase = schedule.next(version, rows);
    publish();
    if (!cycle && version >= KEPT) discard(version - KEPT);
  }

  private void publish() throws IOException {
    run.snapshots()
        .publish(
            version,
            directory -> {
              var policy = new PolicyCheckpoint(directory);
              learner.write(policy.model());
              policy.seal(version);
            });
  }

  private void report() {
    long now = System.nanoTime();
    double seconds = (now - published) * 1e-9;
    log.info(
        "Published policy {}: rows={} steps={} rowsPerSecond={} waited={}s collected={} {}",
        version,
        rows,
        learner.steps(),
        Math.round((rows - publishedRows) / seconds),
        "%.1f".formatted(waited * 1e-9),
        buffer.total(),
        learner.report().describe());
    published = now;
    publishedRows = rows;
    waited = 0;
  }

  private void fit(RankFit ranks) {
    try {
      ranks.run(() -> closing);
    } catch (Throwable failure) {
      Worker.fail(log, failure);
    }
  }

  @Override
  public void close() throws InterruptedException {
    closing = true;
    if (fitting != null) fitting.join();
    planner.close();
    learner.close();
    buffer.close();
  }
}
