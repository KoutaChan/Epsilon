package com.epsilon.prism.train;

import com.epsilon.agent.run.ControlRequests;
import com.epsilon.agent.run.Ending;
import com.epsilon.agent.run.Halt;
import com.epsilon.agent.run.Jars;
import com.epsilon.agent.run.RunControl;
import com.epsilon.agent.run.RunDirectory;
import com.epsilon.agent.run.RunStatus.State;
import com.epsilon.agent.run.SafePoint;
import com.epsilon.agent.run.SettingsRow;
import com.epsilon.agent.run.SettingsRows;
import com.epsilon.agent.run.StatusFile;
import com.epsilon.agent.run.TrainLock;
import com.epsilon.agent.settings.RecordFile;
import com.epsilon.agent.settings.SettingsException;
import com.epsilon.prism.train.run.TrainingRun;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import java.util.Optional;
import java.util.function.BooleanSupplier;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * 学習の起動役。更新と自己対戦のプロセスを起こし、止める要求に従う。どれかが落ちたら全て止め、最後に保存した所から起こし直す。
 */
public final class Supervisor {

  private static final Logger log = LoggerFactory.getLogger(Supervisor.class);

  /** 子のプロセスと、止める要求を見る間隔。 */
  private static final Duration POLL = Duration.ofMillis(500);

  /** 保存した所が進まないまま続けて落ちたら、あきらめる回数。 */
  private static final int ATTEMPTS = 3;

  /** 子のプロセスを止める理由。 */
  private enum Event {
    /** 止める要求か期限が来た。 */
    DUE,
    /** 更新のプロセスが、決めた行数まで学び終えた。 */
    FINISHED,
    /** どれかのプロセスが落ちた。 */
    FAILED
  }

  /** 子のプロセスの起こし方を決める。先頭は更新のプロセス。 */
  @FunctionalInterface
  interface Commands {
    List<ProcessBuilder> build(TrainingRun run, TrainingSettings settings, int row);
  }

  private final TrainingRun run;
  private final int row;
  private final List<ProcessBuilder> commands;
  private final StatusFile status;
  private final RunControl control;

  /** 子のプロセスを止めて、要求を確かめる所。 */
  private SafePoint point = SafePoint.launch();

  /** 見つけた最も新しい方策の番号。まだ無ければ −1。 */
  private int version;

  private Supervisor(
      TrainingRun run,
      SettingsRow row,
      List<ProcessBuilder> commands,
      StatusFile status,
      RunControl control) {
    this.run = run;
    this.row = row.row();
    this.commands = commands;
    this.status = status;
    this.control = control;
  }

  /**
   * 学習を始めるか、続きから進める。
   *
   * @param root 設定を書いた学習のディレクトリ
   * @param limit この時間が過ぎたら、保存して終わる。無ければ null
   * @param signalled 止まる合図があったか
   */
  public static Ending run(Path root, Duration limit, BooleanSupplier signalled)
      throws IOException, InterruptedException {
    return run(root, limit, signalled, ProcessCommands::build);
  }

  static Ending run(Path root, Duration limit, BooleanSupplier signalled, Commands commands)
      throws IOException, InterruptedException {
    var directory = new RunDirectory(root);
    SettingsRow row = new SettingsRows(directory).latest();
    TrainingSettings settings = row.bind(TrainingSettings.class).value();
    var run = new TrainingRun(directory);
    List<String> problems = settings.problems(directory);
    if (!problems.isEmpty()) throw new SettingsException(problems);
    try (var lock = TrainLock.hold(directory.trainLock());
        var status = StatusFile.open(directory, Jars.running())) {
      try {
        run.create();
        new ControlRequests(directory).clearStopped();
        status.launched(row.row());
        log.info("Training with settings row {}; the processes log to {}", row.row(), run.logs());
        List<ProcessBuilder> children = commands.build(run, settings, row.row());
        RunControl control = RunControl.open(directory, status, signalled, limit, POLL);
        return new Supervisor(run, row, children, status, control).supervise();
      } catch (IOException | RuntimeException failure) {
        status.state(State.FAILED, null, failure.toString());
        throw failure;
      }
    }
  }

  private Ending supervise() throws IOException, InterruptedException {
    int failures = 0;
    String unsaved = null;
    while (true) {
      Optional<Halt> halt = control.check(point);
      if (halt.isPresent()) {
        if (unsaved != null) throw new IOException(unsaved);
        return halt.get().ending();
      }
      if (unsaved != null) log.warn("{}; continuing from the last saved state", unsaved);
      unsaved = null;
      version = rewind();
      status.iteration(version + 1, row);
      long rows = rows();
      var children = new ChildProcesses(commands);
      Event event;
      try (children) {
        event = watch(children);
      }
      String exits = "The training processes exited with " + children.exits();
      if (children.firstSaved()) {
        follow();
        if (!children.allSaved()) {
          log.warn("{}; the last results of self-play may be missing; see {}", exits, run.logs());
        }
      } else {
        unsaved = exits + " before the trainer saved; see " + run.logs();
      }
      if (event == Event.FINISHED) {
        status.state(State.FINISHED, null, null);
        return Ending.FINISHED;
      }
      if (event == Event.FAILED) {
        failures = rows() > rows ? 1 : failures + 1;
        if (failures == ATTEMPTS) throw new IOException(exits + "; see " + run.logs());
        if (unsaved == null) log.warn("{}; starting them again", exits);
        point = SafePoint.launch();
      }
    }
  }

  /**
   * 新しく公開された方策があれば、状態に書く。
   *
   * @return 新しい方策があったか
   */
  private boolean follow() throws IOException {
    int latest = run.snapshots().latest();
    if (latest <= version) return false;
    version = latest;
    status.iteration(version + 1, row);
    return true;
  }

  /**
   * 最後に保存した所より後に公開した物を消す。自己対戦は、起きるとすぐに最新の方策を読む。
   *
   * @return 残った中で最も新しい方策の番号
   */
  private int rewind() throws IOException {
    // 前の起動役だけが落ちていれば、残った更新のプロセスが保存して終わるのを待つ。
    try (var lock = TrainLock.hold(run.lock())) {
      int saved = Trainer.saved(run);
      run.snapshots().rewind(saved);
      // まだ何も保存していなければ、別の学習からの引き継ぎを、初めからやり直す。
      run.ranks().rewind(saved < 0 ? -1 : run.ranks().latest());
      return run.snapshots().latest();
    }
  }

  /** 子のどれかが終わるか、止まる時が来るまで待つ。 */
  private Event watch(ChildProcesses children) throws IOException, InterruptedException {
    while (children.allAlive()) {
      Thread.sleep(POLL);
      if (follow() && (due(SafePoint.iteration()) || due(SafePoint.jobs()))) return Event.DUE;
      if (due(SafePoint.waiting("train"))) return Event.DUE;
    }
    return children.firstFinished() ? Event.FINISHED : Event.FAILED;
  }

  private boolean due(SafePoint next) throws IOException {
    point = next;
    return control.due(next);
  }

  /** 最後に保存した所までの行数。まだ保存していなければ −1。 */
  private long rows() throws IOException {
    Path state = run.directory().state();
    if (Files.notExists(state)) return -1;
    return RecordFile.read(TrainingProgress.class, state).value().rows();
  }
}
