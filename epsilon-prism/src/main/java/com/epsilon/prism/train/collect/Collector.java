package com.epsilon.prism.train.collect;

import ai.djl.Device;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.util.SeedMixer;
import com.epsilon.prism.Resources;
import com.epsilon.prism.inference.PolicyCheckpoint;
import com.epsilon.prism.train.rank.FinalRanks;
import com.epsilon.prism.train.rank.GrpEnsemble;
import com.epsilon.prism.train.run.TrainingRun;
import java.io.IOException;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.BooleanSupplier;
import java.util.function.Supplier;
import java.util.stream.IntStream;
import java.util.stream.LongStream;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/** 公開された最新の方策で自己対戦を続け、打ち比べた結果と終わった半荘を書き出す。 */
public final class Collector {
  private static final Logger log = LoggerFactory.getLogger(Collector.class);
  private static final int WALLS = 0x574c;
  private static final int BATCH = 1536;
  private static final int POLL_MILLIS = 5;

  /**
   * @param reward 配点。効用は {@link RankReward#utilities()}
   * @param cohort 1 つの組にまとめる比較の数
   * @param games 1 つのファイルにまとめる半荘の数
   * @param balance 更新側が比較に掛ける重みの、散らばりの見積もりに対する指数
   * @param index 収集側の番号（0 から）。牌山の列と書くファイルの名前を分ける
   * @param shared 更新も受け持つ GPU で動くか。推論を重ねる数は {@link CollectSettings#sharedStreams} になり、更新側が休む合図を出している間は新しい計算を休む
   */
  public record Plan(
      Variant variant,
      RankReward reward,
      long seed,
      CollectSettings settings,
      int cohort,
      int games,
      double balance,
      int index,
      boolean shared) {
    public Plan {
      if (variant == null || reward == null || settings == null)
        throw new IllegalArgumentException("Collection requires a variant, reward and settings");
      reward.requireSeats(variant);
      if (cohort < 1 || games < 1)
        throw new IllegalArgumentException(
            "Expected positive file sizes: " + cohort + " comparisons, " + games + " games");
      if (!(balance >= 0 && balance <= 1))
        throw new IllegalArgumentException("Expected balance in [0, 1]: " + balance);
      if (index < 0) throw new IllegalArgumentException("Negative collector index: " + index);
    }

    int streams() {
      return shared ? settings.sharedStreams() : settings.streams();
    }

    /** 1 スレッド分だけで十分な行数がある場合は、ほかの対局を待たない。 */
    int limit() {
      return Math.max(1, BATCH - 2 * settings.tables());
    }

    /** 打牌に複数の席が応じ、同じ卓で何行か必要になる分を見込む。 */
    int rows() {
      return limit() - 1 + settings.tables() + settings.tables() / 8;
    }
  }

  private final TrainingRun run;
  private final Plan plan;
  private final Supplier<Policies> open;

  public Collector(Device device, TrainingRun run, Plan plan) {
    this(run, plan, () -> new KernelPolicies(device, plan.variant(), plan.streams(), plan.rows()));
    if (device == null || !device.isGpu())
      throw new IllegalArgumentException("Collection needs a GPU: " + device);
  }

  Collector(TrainingRun run, Plan plan, Supplier<Policies> open) {
    if (run == null || plan == null)
      throw new IllegalArgumentException("Missing training run or collection plan");
    this.run = run;
    this.plan = plan;
    this.open = open;
  }

  private boolean paused() {
    return plan.shared() && Files.exists(run.hold());
  }

  /** 合図があるまで続け、残った分を書いて戻る。 */
  public void run(BooleanSupplier stopping) throws Exception {
    if (stopping == null) throw new IllegalArgumentException("Missing stop signal");
    while (!stopping.getAsBoolean()) {
      int first = run.snapshots().latest();
      if (first >= 0 && !paused()) {
        try (var policies = open.get();
            var pools = new Resources()) {
          new Session(policies, pools).collect(first, stopping);
        }
        return;
      }
      Thread.sleep(POLL_MILLIS);
    }
  }

  /** 起動してから停止するまでの対局と、打っている方策。 */
  private final class Session {
    private final Policies source;
    private final Resources pools;
    private final double[] utilities = plan.reward().utilities();
    private final Sampler sampler =
        new Sampler(
            plan.variant(),
            plan.settings().worth(),
            plan.balance(),
            utilities,
            plan.seed() + plan.index());
    private final List<Member> members = new ArrayList<>();
    private final List<SelfPlay> players = new ArrayList<>();

    /** この収集側を前に起動した回数。牌山の列と、書くファイルの名前を分ける。 */
    private final int starts;

    private final CollectionFiles output;

    /** 最後に読んだ方策と、局末の見込みの番号。 */
    private int version;

    private int ranks = -1;
    private Totals reported;

    Session(Policies source, Resources pools) throws IOException {
      this.source = source;
      this.pools = pools;
      starts = run.starts(plan.index());
      output = new CollectionFiles(run, plan, starts);
    }

    private void start(int first) throws Exception {
      version = first;
      int networks = source.read(new PolicyCheckpoint(run.snapshots().path(first)));
      int streams = plan.streams();
      int count = Math.min(networks, streams);
      for (int i = 0; i < count; i++) {
        int network = (int) (((long) plan.index() + i) % networks);
        int[] assigned = IntStream.iterate(i, s -> s < streams, s -> s + count).toArray();
        var progress = new Progress(sampler, utilities);
        members.add(new Member(progress, source, network, assigned, plan.limit(), pools));
      }
      updateRanks();
      for (var member : members) member.renew(first, false);
      long seed = SeedMixer.derive(plan.seed(), WALLS, plan.index(), starts);
      var next = new AtomicLong();
      for (int worker = 0; worker < plan.settings().workers(); worker++) {
        var progress = members.get(worker % streams % count).progress;
        var walls =
            LongStream.generate(() -> SeedMixer.derive(seed, WALLS, next.getAndIncrement()));
        players.add(new SelfPlay(plan.variant(), plan.settings(), walls.iterator(), progress));
      }
      reported = new Totals(players, members);
    }

    private void updateRanks() throws IOException {
      int latest = run.ranks().latest();
      if (latest <= ranks) return;
      FinalRanks outlook = GrpEnsemble.read(run.ranks().path(latest), plan.variant());
      for (var member : members) member.progress.outlook = outlook;
      ranks = latest;
    }

    /** 最も遅れているネットワークが打っている方策の番号。 */
    private int played() {
      return members.stream().mapToInt(Member::version).min().orElseThrow();
    }

    /** 席の空いたネットワークから、最新の方策に替える。 */
    private void updatePolicies() throws Exception {
      int latest = run.snapshots().latest();
      if (latest > version) {
        source.read(new PolicyCheckpoint(run.snapshots().path(latest)));
        version = latest;
      }
      int played = played();
      boolean due = sampler.due();
      for (var member : members) member.renew(version, due);
      if (played() > played) report(played);
    }

    private void report(int played) {
      var now = new Totals(players, members);
      now.report(log, played, reported);
      reported = now;
    }

    private void pause(boolean pause) {
      for (var member : members) member.progress.paused = pause;
    }

    void collect(int first, BooleanSupplier stopping) throws Exception {
      start(first);
      // 最初の重みを載せている間にも、更新側が休む合図を出すことがある。
      pause(paused());
      var jobs = new ArrayList<Future<Void>>();
      try (var workers = Executors.newFixedThreadPool(players.size())) {
        try {
          for (var player : players)
            jobs.add(
                workers.submit(
                    (Callable<Void>)
                        () -> {
                          player.play();
                          return null;
                        }));
          while (!stopping.getAsBoolean()) {
            for (var job : jobs) {
              if (job.isDone()) {
                job.get();
                throw new IllegalStateException("A self-play worker stopped unexpectedly");
              }
            }
            boolean held = paused();
            if (held) pause(true);
            output.flush(members, played(), false);
            updateRanks();
            updatePolicies();
            // 更新側は、公開した後に休む合図を消す。消えたのを見てから替えれば、再開した局は最初から新しい方策で打つ。
            if (!held) pause(paused());
            Thread.sleep(POLL_MILLIS);
          }
        } finally {
          for (var member : members) member.progress.stopped = true;
        }
        for (var job : jobs) job.get();
      }
      output.flush(members, played(), true);
      report(played());
    }
  }
}
