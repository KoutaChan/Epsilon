package com.epsilon.prism.train.rank;

import com.epsilon.agent.run.DurableFiles;
import com.epsilon.agent.settings.RecordFile;
import com.epsilon.grp.GrpNetwork;
import com.epsilon.grp.GrpShape;
import com.epsilon.grp.train.GameRecord;
import com.epsilon.grp.train.GameRecordCodec;
import com.epsilon.grp.train.GrpInit;
import com.epsilon.grp.train.GrpRows;
import com.epsilon.grp.train.GrpSlice;
import com.epsilon.grp.train.GrpTrained;
import com.epsilon.grp.train.GrpTrainer;
import com.epsilon.grp.train.GrpTrainingRule;
import com.epsilon.grp.train.RateSchedule;
import com.epsilon.grp.train.RecencyWindow;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.util.SeedMixer;
import com.epsilon.prism.train.run.Inbox;
import com.epsilon.prism.train.run.Numbered;
import com.epsilon.prism.train.run.TrainingRun;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.DoubleSummaryStatistics;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Set;
import java.util.function.BooleanSupplier;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * 終わった半荘の記録から、局末の見込みのモデルを作り直す。
 *
 * <p>新しい半荘が貯まるたびに、今のモデルの続きから学ぶ。前に作り直した後に届いた半荘の一部は学ばずに取り置き、その外れが今のモデルより小さくなった時だけ公開する。
 */
public final class RankFit {

  private static final Logger log = LoggerFactory.getLogger(RankFit.class);

  /** 取り置く半荘は、新しく届いた半荘のこの数に 1 つで、多くても HELD 個ほど。 */
  private static final int SHARE = 8;

  private static final int HELD = 16384;

  /** 公開したモデルと一緒に残す、学習に使った半荘の範囲。 */
  private static final String SEEN = "seen.json";

  /** 残しておく公開済みのモデルの数。 */
  private static final int KEPT = 3;

  /** 学ぶ行を足す時の組の番号の始まりと、組の数の上限。 */
  private static final int FIRST = RecencyWindow.SKIPPED_COHORTS + 1;

  private static final int COHORTS = 256;

  /** 1 回の作り直しで、学ぶ行を少なくとも何周するか。 */
  private static final int PASSES = 2;

  /** 勾配のノルムの上限。 */
  private static final int CLIP = 10;

  /** 新しい半荘を探す間隔。 */
  private static final Duration POLL = Duration.ofSeconds(5);

  private static final long SEED = 0x7265666974L;
  private static final long HOLD = 0x686f6c64L;

  /**
   * 半荘の記録の 1 ファイル。ファイル名の時刻は書き出しの前に決まるので、更新側が受け取った順に数える。
   *
   * @param games このファイルの半荘数
   * @param end このファイルまでに受け取った半荘の累計
   */
  private record Part(String name, int games, long end) {
    long start() {
      return end - games;
    }
  }

  /**
   * 作り直しの範囲。最初のファイルは途中から使うことがある。
   *
   * @param from 範囲より前の半荘数
   * @param games 範囲内の半荘数
   * @param fresh そのうち、前に作り直した後に届いた半荘数
   */
  private record Window(List<Part> parts, long from, int games, int fresh) {}

  /**
   * 最後に作り直した時に、どこまでの半荘を見たか。公開しなかった時も残す。
   *
   * @param number 作り直した後の公開番号。不採用なら、比較したモデルの番号
   * @param games 使った半荘の数
   * @param kept 残すファイルを受け取った順に並べたもの
   * @param removed 今回外したファイルの名前。削除の途中で止まっても、次に数える前に消す
   */
  private record Seen(int number, int games, List<Part> kept, List<String> removed) {

    static Seen empty(int number) {
      return new Seen(number, 0, List.of(), List.of());
    }

    long end() {
      return kept.isEmpty() ? 0 : kept.getLast().end;
    }

    boolean covers(Part part) {
      return part.end <= end();
    }
  }

  /**
   * @param train 学ぶ局末
   * @param stop 学ぶ間の外れを確かめる局末
   * @param held 学ばずに取り置いた半荘
   */
  private record Data(GrpRows train, GrpRows stop, List<GameRecord> held) {

    /** 学ぶ・確かめる・比べる局末が全てあるか。分け方は半荘の ID で決まるので、半荘が少ないとどれかが無いことがある。 */
    boolean complete() {
      return train.size() > 0
          && stop.size() > 0
          && held.stream().anyMatch(game -> !game.handEnds().isEmpty());
    }
  }

  /** 取り置いた半荘の局末 1 つあたりの、今のモデルと作り直したモデルの外れ。 */
  private record Loss(double before, double after) {}

  private final Inbox games;
  private final Numbered published;
  private final Path rejected;
  private final Variant variant;
  private final RankSettings settings;
  private final GrpShape shape;
  private final long seed;

  /** 受け取った順。再開時には前に見た分を先に戻し、名前の時刻が古くても未読のものは後ろに足す。 */
  private final LinkedHashMap<String, Part> known = new LinkedHashMap<>();

  private Seen seen;

  /** 公開済みの最も新しいモデル。まだ無ければ null。 */
  private GrpEnsemble current;

  public RankFit(TrainingRun run, Variant variant, RankSettings settings, long seed)
      throws IOException {
    games = run.games();
    published = run.ranks();
    rejected = published.parent().resolve("rejected.json");
    this.variant = variant;
    this.settings = settings;
    shape = settings.shape(variant);
    this.seed = seed;
    int latest = published.latest();
    current = latest < 0 ? null : GrpEnsemble.read(published.path(latest), variant);
    seen = last(latest);
    for (Part part : seen.kept) known.put(part.name, part);
    discard(seen.removed);
  }

  /** 次に範囲を確定すると削除対象の記録も置き換わるので、それまでに削除をディスクに反映する。 */
  private void discard(List<String> names) throws IOException {
    if (names.isEmpty()) return;
    Set<String> removed = Set.copyOf(names);
    for (String name : removed) known.remove(name);
    for (Path path : games.arrived()) {
      if (removed.contains(path.getFileName().toString())) Files.delete(path);
    }
    DurableFiles.syncDirectory(games.directory());
  }

  /** 不採用の記録は、比較したモデルがまだ最新の時だけ使う。引き継いだ番号 0 にはこの学習の記録が無い。 */
  private Seen last(int latest) throws IOException {
    if (Files.exists(rejected)) {
      Seen tried = RecordFile.read(Seen.class, rejected).value();
      if (tried.number == latest) return tried;
    }
    if (latest < 0) return Seen.empty(latest);
    Path path = published.path(latest).resolve(SEEN);
    if (latest == 0 && Files.notExists(path)) return Seen.empty(latest);
    Seen accepted = RecordFile.read(Seen.class, path).value();
    if (accepted.number != latest) throw new IOException("Wrong rank model number in " + path);
    return accepted;
  }

  /** stopping が真になるまで、半荘が貯まるたびに作り直す。作り直しに掛かったのと同じ時間は、次を始めない。 */
  public void run(BooleanSupplier stopping) throws IOException, InterruptedException {
    while (!stopping.getAsBoolean()) {
      long start = System.nanoTime();
      long rest = fit(stopping) ? System.nanoTime() - start : 0;
      long resume = System.nanoTime() + Math.max(rest, POLL.toNanos());
      while (System.nanoTime() < resume && !stopping.getAsBoolean()) Thread.sleep(100);
    }
  }

  /**
   * 新しい半荘が足りていれば、1 回作り直す。
   *
   * @param stopping 真になったら、公開せずに戻る
   * @return 作り直したか。外れが小さくならずに公開しなかった時も、途中で止めた時も真
   */
  boolean fit(BooleanSupplier stopping) throws IOException {
    List<Part> all = parts();
    Window window = window(all);
    if (window.games < settings.first()
        || 2L * window.fresh < Math.min(seen.games, settings.games())) {
      return false;
    }
    long start = System.nanoTime();
    int number = seen.number + 1;
    Data data = read(window, stopping);
    if (data != null && !data.complete()) return false;
    GrpEnsemble next = data == null ? null : fit(data, number, stopping);
    if (next == null || stopping.getAsBoolean()) return true;
    Loss loss = evaluate(next, data.held, stopping);
    if (loss == null) return true;
    if (Double.isNaN(loss.after) || Double.isNaN(loss.before)) {
      throw new IOException("The rank models cannot be compared: " + loss);
    }
    boolean better = loss.after < loss.before;
    List<Part> old = all.subList(0, all.size() - window.parts.size());
    var tried =
        new Seen(
            better ? number : seen.number,
            window.games,
            window.parts,
            old.stream().map(Part::name).toList());
    if (stopping.getAsBoolean()) return true;
    if (better) publish(tried, next);
    else DurableFiles.writeExclusive(rejected, tried);
    seen = tried;
    discard(seen.removed);
    log.info(
        "Rank models {}: games={} new={} held={} loss={} before={} seconds={}",
        better ? "published as " + number : "kept",
        window.games,
        window.fresh,
        data.held.size(),
        "%.5f".formatted(loss.after),
        "%.5f".formatted(loss.before),
        "%.1f".formatted((System.nanoTime() - start) * 1e-9));
    return true;
  }

  /** 届いている記録。古い順。 */
  private List<Part> parts() throws IOException {
    long end = known.isEmpty() ? 0 : known.lastEntry().getValue().end;
    for (Path path : games.arrived()) {
      String name = path.getFileName().toString();
      if (known.containsKey(name)) continue;
      int count = GameRecordCodec.read(path).games().size();
      end += count;
      known.put(name, new Part(name, count, end));
    }
    return List.copyOf(known.values());
  }

  /** 作り直しに使う、新しい方からの記録。打ち方が大きく変わる初めのうちは、作り直しに足りる限り、これまでに集めた半荘の後ろの半分だけにする。 */
  private Window window(List<Part> all) {
    if (all.isEmpty()) return new Window(List.of(), 0, 0, 0);
    long end = all.getLast().end;
    long limit = Math.min(settings.games(), Math.max(settings.first(), Math.ceilDiv(end, 2L)));
    long from = Math.max(all.getFirst().start(), end - limit);
    int first = 0;
    while (first < all.size() && all.get(first).end <= from) first++;
    int count = Math.toIntExact(end - from);
    int fresh = Math.toIntExact(end - Math.max(from, seen.end()));
    return new Window(List.copyOf(all.subList(first, all.size())), from, count, fresh);
  }

  /** 半荘を読んで分ける。途中で止める時は null。 */
  private Data read(Window window, BooleanSupplier stopping) throws IOException {
    double share = Math.min(1. / SHARE, (double) HELD / window.fresh);
    List<Part> parts = window.parts;
    int cohorts = Math.min(parts.size(), COHORTS);
    GrpRows.Builder train = rows(cohorts);
    var stop = new ArrayList<GameRecord>();
    var held = new ArrayList<GameRecord>();
    for (int c = 0; c < cohorts; c++) {
      if (stopping.getAsBoolean()) return null;
      var learned = new ArrayList<GameRecord>();
      int from = parts.size() * c / cohorts;
      int to = parts.size() * (c + 1) / cohorts;
      for (Part part : parts.subList(from, to)) {
        boolean old = seen.covers(part);
        Path path = games.directory().resolve(part.name);
        List<GameRecord> records = GameRecordCodec.read(path).games();
        int skip = Math.toIntExact(Math.max(0, window.from - part.start()));
        for (GameRecord game : records.subList(skip, records.size())) {
          if (!old && uniform(game.gameId()) < share) held.add(game);
          else if (GrpSlice.of(game.gameId()) == GrpSlice.STOP) stop.add(game);
          else learned.add(game);
        }
      }
      train.add(FIRST + c, learned);
    }
    return new Data(train.build().train(), rows(1).add(FIRST, stop).build().stop(), held);
  }

  private GrpRows.Builder rows(int cohorts) {
    RecencyWindow window = RecencyWindow.uniform(FIRST + cohorts - 1, cohorts);
    return GrpRows.builder(variant, window);
  }

  /** 半荘の ID だけで決まる、0 以上 1 未満の値。 */
  private static double uniform(long game) {
    return (SeedMixer.mix64(game ^ HOLD) >>> 11) * 0x1p-53;
  }

  /** モデルを 1 つずつ学ぶ。今のモデルと形が同じなら続きから、違えば白紙から始める。途中で止める時は null。 */
  private GrpEnsemble fit(Data data, int number, BooleanSupplier stopping) {
    double epochs = (double) settings.steps() * settings.rows() / data.train.size();
    var networks = new ArrayList<GrpNetwork>();
    for (int k = 0; k < settings.members(); k++) {
      GrpNetwork start = start(k);
      var rule =
          new GrpTrainingRule(
              start == null ? GrpInit.SCRATCH : GrpInit.WARM,
              start == null ? settings.scratchRate() : settings.warmRate(),
              0,
              Math.max(PASSES, (int) Math.round(epochs)),
              settings.rows(),
              CLIP,
              1,
              1,
              SeedMixer.derive(seed, SEED, number, k),
              RateSchedule.LINEAR);
      GrpTrained trained =
          GrpTrainer.train(shape, start, data.train, data.stop, rule, settings.threads(), stopping);
      if (trained.network() == null) return null;
      networks.add(trained.network());
    }
    return new GrpEnsemble(networks);
  }

  private GrpNetwork start(int k) {
    if (current == null || k >= current.networks().size()) return null;
    GrpNetwork network = current.networks().get(k);
    return network.shape().equals(shape) ? network : null;
  }

  /** 取り置いた半荘ごとに両方のモデルを評価する。途中で止める時は null。 */
  private Loss evaluate(GrpEnsemble next, List<GameRecord> held, BooleanSupplier stopping) {
    var before = new DoubleSummaryStatistics();
    var after = new DoubleSummaryStatistics();
    long ends = 0;
    for (GameRecord game : held) {
      if (stopping.getAsBoolean()) return null;
      if (current != null) before.accept(current.loss(game));
      after.accept(next.loss(game));
      ends += game.handEnds().size();
    }
    return new Loss(
        current == null ? Double.POSITIVE_INFINITY : before.getSum() / ends, after.getSum() / ends);
  }

  /** モデルと、作り直しに使った範囲を同じ公開で確定する。 */
  private void publish(Seen tried, GrpEnsemble next) throws IOException {
    published.publish(
        tried.number,
        directory -> {
          next.write(directory);
          DurableFiles.writeExclusive(directory.resolve(SEEN), tried);
        });
    if (tried.number >= KEPT) published.delete(tried.number - KEPT);
    current = next;
  }
}
