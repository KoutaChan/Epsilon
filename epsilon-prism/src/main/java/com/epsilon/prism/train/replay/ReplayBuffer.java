package com.epsilon.prism.train.replay;

import com.epsilon.base.io.AtomicFiles;
import com.epsilon.mahjong.util.SeedMixer;
import com.epsilon.prism.train.compare.CohortFile;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.SplittableRandom;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;
import java.util.stream.IntStream;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * 集めた比較の置き場。全てのネットワークが同じ組を、それぞれの順で読む。
 *
 * <p>どのネットワークも、届いた組を 1 度ずつ読み、間隔を空けてから読み直す。上限を超えたら、全てのネットワークが使い切った組、全てが 1 度は読んだ組、残りの順に、古い物から捨てる。
 *
 * <p>容量に収まらない時も、最初に学ぶまでに集める件数と、次の抽選に足りずに待っている件数は、組の単位で残す。
 *
 * <p>組の出入りと順番は、呼んだスレッドが決める。ファイルを開いて混ぜる所だけを、別のスレッドへ渡す。どのメソッドも、1 本のスレッドから呼ぶ。
 */
public final class ReplayBuffer implements AutoCloseable {

  private static final Logger log = LoggerFactory.getLogger(ReplayBuffer.class);

  /** 1 本のネットワークが、混ぜるために開いておく件数。 */
  static final int WINDOW = 1 << 16;

  /** 初めのうち、混ぜるために残す件数を、読んだ件数のこの数分の 1 まで増やす。 */
  private static final int WARMUP = 8;

  private static final String SUFFIX = ".bin";

  /** 捨ててよい順の 3 つの組分け。 */
  private enum Stage {
    /** まだ読んでいないネットワークがある。 */
    UNREAD,
    /** 全てのネットワークが 1 度は読んだ。 */
    READ,
    /** 全てのネットワークが使い切った。 */
    SPENT
  }

  /** 1 本のネットワークが引いた比較を、次に引く前に使う処理。 */
  @FunctionalInterface
  public interface Use<T> {
    T apply(int network, Draw draw);
  }

  /** 終わりをまだ確かめていない抽選。 */
  private record Pending(CompletableFuture<?> result, List<Cohort> finished) {}

  private final Path directory;
  private final ReplaySettings settings;
  private final int seats;
  private final List<ReadingOrder> orders;
  private final List<ReplayPool> pools;
  private final TreeMap<Integer, Cohort> cohorts = new TreeMap<>();
  private final List<TreeSet<Cohort>> stages = new ArrayList<>();
  private final List<Pending> pending = new ArrayList<>();

  /** 最後の同期から後に組を引き取った元のディレクトリ。 */
  private final Set<Path> sources = new HashSet<>();

  /** 同期していない組の先頭の番号。 */
  private int unsynced;

  /** 次に届く組の番号。 */
  private int next;

  /** これまでに届いた比較の件数。 */
  private long total;

  /** 1 本のネットワークが読んだ行数。頼んだ抽選の分も入る。 */
  private long clock;

  /** ほかの学習から引き継いだ行数。最初の抽選までは clock と等しい。 */
  private long start;

  /** 比較が足りない時に、次の抽選まで確保する件数。 */
  private int waitingFor;

  private long rows;
  private long bytes;

  /**
   * @param directory 組のファイルを置くディレクトリ
   * @param networks 並べて学ぶネットワークの数
   * @param seats 席の数
   */
  public ReplayBuffer(Path directory, ReplaySettings settings, int networks, int seats) {
    this.directory = directory;
    this.settings = settings;
    this.seats = seats;
    orders = IntStream.range(0, networks).mapToObj(ReadingOrder::new).toList();
    pools = IntStream.range(0, networks).mapToObj(k -> new ReplayPool(seats)).toList();
    for (Stage stage : Stage.values()) {
      stages.add(new TreeSet<>(Comparator.comparingInt((Cohort cohort) -> cohort.number)));
    }
  }

  /** これまでに届いた比較の件数。何度読んでも増えない。 */
  public long total() {
    return total;
  }

  /** 1 本のネットワークが読んだ行数。まだ終わっていない抽選の分も入る。 */
  public long clock() {
    return clock;
  }

  private Path path(int number) {
    return directory.resolve(number + SUFFIX);
  }

  /** 届いたファイルを引き取り、読めるようにする。 */
  public void receive(Path arrived) throws IOException {
    sources.add(arrived.toAbsolutePath().getParent());
    register(arrived, next);
  }

  /** 通常の受け取りでも、保存後に届いた組の回収でも、番号を付ける前に中身を確かめる。 */
  private void register(Path file, int number) throws IOException {
    var checked = CohortFile.verify(file, seats);
    if (checked.isEmpty()) {
      log.warn("Discarding empty or damaged cohort {}", file);
      Files.delete(file);
      return;
    }
    Path target = path(number);
    if (!file.equals(target)) Files.move(file, target, StandardCopyOption.ATOMIC_MOVE);
    next = number + 1;
    CohortFile.Header header = checked.get();
    var cohort = new Cohort(number, header.rows(), header.bytes(), orders.size());
    keep(cohort);
    for (ReadingOrder order : orders) order.add(cohort);
    total += header.rows();
    trim();
  }

  private void keep(Cohort cohort) {
    cohorts.put(cohort.number, cohort);
    stages.get(stage(cohort).ordinal()).add(cohort);
    rows += cohort.rows;
    bytes += cohort.bytes;
  }

  private Stage stage(Cohort cohort) {
    int least = cohort.leastUses();
    return least >= settings.uses() ? Stage.SPENT : least > 0 ? Stage.READ : Stage.UNREAD;
  }

  /** 登録から外し、開いている比較と組のファイルを捨てる。 */
  private void discard(Cohort cohort) throws IOException {
    cohorts.remove(cohort.number);
    stages.get(stage(cohort).ordinal()).remove(cohort);
    for (ReadingOrder order : orders) order.remove(cohort);
    for (ReplayPool pool : pools) pool.discard(cohort);
    rows -= cohort.rows;
    bytes -= cohort.bytes;
    Files.deleteIfExists(path(cohort.number));
  }

  private void trim() throws IOException {
    if (bytes <= settings.bytes()) return;
    settle();
    int minimum = Math.max(waitingFor, clock == start ? settings.first() : 0);
    while (bytes > settings.bytes() && cohorts.size() > 1) {
      for (TreeSet<Cohort> stage : stages.reversed()) {
        if (stage.isEmpty()) continue;
        Cohort oldest = stage.first();
        if (rows - oldest.rows < minimum) return;
        discard(oldest);
        break;
      }
    }
  }

  /** 今の 1 件あたりの大きさで、上限までに置ける件数。 */
  private long capacity() {
    return bytes == 0 ? 0 : (long) ((double) settings.bytes() * rows / bytes);
  }

  /**
   * ネットワークが、読み終えた組を読み直すまでに空ける行数。
   *
   * <p>最も長く空けるネットワークも捨てられる前に読めるように、次の 1 組と、混ぜて読み終えるまでに進む分を残す。
   */
  private long interval(int network) {
    double room = capacity() - settings.cohort() - 2. * WINDOW;
    double longest = room / (1 + settings.stagger() * (orders.size() - 1));
    double wanted = Math.max(settings.spacing(), settings.stretch() * clock);
    return Math.max(1, (long) (Math.min(longest, wanted) * (1 + settings.stagger() * network)));
  }

  private long due(int network) {
    return clock - interval(network);
  }

  /** 混ぜるために、count 件を読んだ後にも残す件数。 */
  private long reserve(int count) {
    long window = Math.min(WINDOW, capacity() / 2);
    return Math.min(clock / WARMUP, Math.max(0, window - count));
  }

  /**
   * どのネットワークも今すぐ読める行数。混ぜるために残す分は除く。
   *
   * @param count 1 度に引く件数
   * @param want ここまで数えたら打ち切る
   */
  public long available(int count, long want) {
    settle();
    long reserve = reserve(count);
    long least = Long.MAX_VALUE;
    for (int k = 0; k < pools.size(); k++) {
      long open = pools.get(k).size();
      long wanted = want + reserve;
      long closed = open >= wanted ? 0 : orders.get(k).available(due(k), wanted - open);
      least = Math.min(least, open + closed - reserve);
    }
    if (least < count) waitingFor = count;
    return Math.max(0, least);
  }

  /**
   * どのネットワークも count 件ずつ引く。呼ぶ前に、{@link #available} が count 以上である事を確かめる。
   *
   * @param seed 引く順の乱数の種。同じ所から引けば、いつも同じ比較になる
   * @param workers 組を開いて混ぜ、use を呼ぶスレッド
   * @param use 引いた比較を使う処理。1 本のネットワークの分は、引いた順に 1 つずつ呼ぶ
   * @return ネットワークごとの、use の結果
   */
  public <T> List<CompletableFuture<T>> draw(int count, long seed, Executor workers, Use<T> use)
      throws IOException {
    settle();
    var results = new ArrayList<CompletableFuture<T>>();
    for (int k = 0; k < pools.size(); k++) {
      int network = k;
      List<ReplayPool.Opened> opening = opening(k, count);
      ReplayPool pool = pools.get(k);
      var random = new SplittableRandom(SeedMixer.derive(seed, k, clock));
      var finished = new ArrayList<Cohort>();
      CompletableFuture<T> result =
          CompletableFuture.supplyAsync(
              () -> use.apply(network, pool.draw(opening, count, random, finished)), workers);
      pending.add(new Pending(result, finished));
      results.add(result);
    }
    clock += count;
    waitingFor = 0;
    trim();
    return results;
  }

  private List<ReplayPool.Opened> opening(int network, int count) {
    var opening = new ArrayList<ReplayPool.Opened>();
    long open = pools.get(network).size();
    while (open < Math.max(WINDOW, count)) {
      Cohort cohort = orders.get(network).next(due(network));
      if (cohort == null) break;
      opening.add(new ReplayPool.Opened(cohort, path(cohort.number), cohort.uses(network) == 0));
      open += cohort.rows;
    }
    if (open < count) throw new IllegalStateException("Not enough comparisons to draw");
    return opening;
  }

  /** 前の抽選が終わるのを待ち、読み終えた組の次の順番を決める。 */
  private void settle() {
    for (int k = 0; k < pending.size(); k++) {
      pending.get(k).result.join();
      for (Cohort cohort : pending.get(k).finished) finish(k, cohort);
    }
    pending.clear();
  }

  private void finish(int network, Cohort cohort) {
    stages.get(stage(cohort).ordinal()).remove(cohort);
    cohort.finish(network, clock);
    stages.get(stage(cohort).ordinal()).add(cohort);
    if (cohort.uses(network) < settings.uses()) orders.get(network).add(cohort);
  }

  /** 使い切った組を捨てる。保存した状態から同じ順で読み直せるように、状態を保存した直後にだけ呼ぶ。 */
  public void discardSpent() throws IOException {
    settle();
    for (Cohort cohort : List.copyOf(stages.get(Stage.SPENT.ordinal()))) discard(cohort);
  }

  /** ほかの学習の続きから始める時の、1 本のネットワークが読んだ行数を決める。比較を受け取る前に呼ぶ。 */
  public void begin(long clock) {
    start = clock;
    this.clock = clock;
  }

  /** 状態を確定する前に、追加した組の中身と、移動元と移動先の名前の変更をまとめて確定する。 */
  private void sync() throws IOException {
    for (int number : cohorts.tailMap(unsynced).keySet()) AtomicFiles.syncFile(path(number));
    AtomicFiles.syncDirectory(directory);
    for (Path source : sources) AtomicFiles.syncDirectory(source);
    sources.clear();
    unsynced = next;
  }

  public void save(DataOutput out) throws IOException {
    settle();
    sync();
    out.writeInt(next);
    out.writeLong(total);
    out.writeLong(clock);
    out.writeLong(start);
    out.writeInt(waitingFor);
    out.writeInt(cohorts.size());
    for (Cohort cohort : cohorts.values()) cohort.write(out);
    for (ReplayPool pool : pools) pool.write(out);
  }

  /** 保存した後に消えた組は除き、保存した後に届いた組は新しい物として足す。 */
  public void restore(DataInput in) throws IOException {
    next = in.readInt();
    unsynced = next;
    total = in.readLong();
    clock = in.readLong();
    start = in.readLong();
    waitingFor = in.readInt();
    int count = in.readInt();
    for (int i = 0; i < count; i++) {
      var cohort = Cohort.read(in, orders.size());
      if (Files.exists(path(cohort.number))) keep(cohort);
    }
    trim();
    for (int k = 0; k < pools.size(); k++) {
      int network = k;
      var opened = new TreeSet<Integer>();
      pools
          .get(k)
          .restore(
              in,
              number -> {
                Cohort cohort = cohorts.get(number);
                if (cohort == null || cohort.uses(network) >= settings.uses()) return null;
                opened.add(number);
                return new ReplayPool.Opened(cohort, path(number), cohort.uses(network) == 0);
              });
      for (Cohort cohort : cohorts.values()) {
        if (!opened.contains(cohort.number) && cohort.uses(k) < settings.uses()) {
          orders.get(k).add(cohort);
        }
      }
    }
    sweep();
  }

  /** ディレクトリにあって登録の無いファイルのうち、保存した後に届いた物を足し、使い切っていた物を消す。 */
  private void sweep() throws IOException {
    var arrived = new TreeMap<Integer, Path>();
    try (var paths = Files.list(directory)) {
      for (Path path : (Iterable<Path>) paths::iterator) {
        String name = path.getFileName().toString();
        if (!name.endsWith(SUFFIX)) continue;
        int number = Integer.parseInt(name.substring(0, name.length() - SUFFIX.length()));
        if (number >= next) arrived.put(number, path);
        else if (!cohorts.containsKey(number)) Files.delete(path);
      }
    }
    for (var entry : arrived.entrySet()) {
      register(entry.getValue(), entry.getKey());
    }
  }

  @Override
  public void close() {
    pools.forEach(ReplayPool::close);
  }
}
