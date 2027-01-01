package com.epsilon.prism.train.collect;

import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.core.AgariOrder;
import com.epsilon.prism.core.AgariOrder.Order;
import com.epsilon.prism.train.compare.Kind;
import com.epsilon.prism.train.compare.SpreadInputs;
import com.epsilon.prism.train.compare.SpreadModel;
import com.epsilon.prism.train.compare.SpreadNet;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** 本筋の判断から手の表現の射影を求め、見込みの費用が設定に合うように選ぶ確率を調整する。 */
final class WorthFit {
  private static final int N = Projection.INPUT;
  private static final int BATCH = 256;
  private static final int THREADS = 4;

  /** 価値の誤差の大きさの何倍まで離れた手を、入れ替わりうる手と見るか。 */
  private static final double REACH = 4;

  /** 最善を争う確率密度を積分する時の刻み。誤差の標準偏差が1。 */
  private static final double GRID = .5;

  private final Variant variant;
  private final WorthSettings settings;
  private final SpreadModel.Estimate estimate;
  private final SpreadInputs inputs;

  WorthFit(Variant variant, WorthSettings settings, SpreadModel.Estimate estimate) {
    this.variant = variant;
    this.settings = settings;
    this.estimate = estimate;
    inputs = new SpreadInputs(variant);
  }

  /** 作業を分ける範囲を固定し、推論の完了順にかかわらず同じ順に和を取る。 */
  Worth fit(Inference network, long[][] played, double[] costs, double trust) throws Exception {
    var parts = new ArrayList<Part>();
    for (int i = 0; i < THREADS; i++) parts.add(new Part());
    try (var executor = Executors.newFixedThreadPool(THREADS)) {
      sweep(executor, network, played, parts, Part::measure);
      var information = new double[N * N];
      var loss = new double[N * N];
      for (var part : parts) {
        for (int i = 0; i < information.length; i++) {
          information[i] += part.information[i];
          loss[i] += part.loss[i];
        }
      }
      var map = ProjectionFit.projection(information, loss);
      if (map == null) return null;
      var worth = new Worth(map, costs, settings, trust, 1);
      sweep(
          executor,
          network,
          played,
          parts,
          (part, answers, row, o) -> part.price(worth, answers, row, o));
      var offers = new ArrayList<Offer>();
      for (var part : parts) offers.addAll(part.offers);
      if (offers.isEmpty()) return null;
      double budget = settings.spend() * played.length;
      double low = 0;
      double high = 1;
      while (expected(offers, high) < budget && high < 1e30) high *= 4;
      for (int k = 0; k < 50; k++) {
        double middle = (low + high) / 2;
        if (expected(offers, middle) < budget) low = middle;
        else high = middle;
      }
      return worth.with(high);
    }
  }

  private record Offer(double cost, double height) {}

  private static double expected(List<Offer> offers, double rate) {
    double sum = 0;
    for (var offer : offers) sum += offer.cost * Math.min(1, rate * offer.height);
    return sum;
  }

  private interface Visit {
    void at(Part part, Answers answers, int row, Observation observation);
  }

  private static void sweep(
      ExecutorService executor, Inference network, long[][] rows, List<Part> parts, Visit visit)
      throws Exception {
    var jobs = new ArrayList<Callable<Void>>();
    for (int index = 0; index < parts.size(); index++) {
      var part = parts.get(index);
      int start = rows.length * index / parts.size();
      int end = rows.length * (index + 1) / parts.size();
      jobs.add(
          () -> {
            var answers = new Answers();
            for (int at = start; at < end; at += BATCH) {
              int to = Math.min(end, at + BATCH);
              var learners = new boolean[to - at];
              Arrays.fill(learners, true);
              network.infer(Arrays.copyOfRange(rows, at, to), learners, null, answers);
              for (int i = at; i < to; i++)
                visit.at(part, answers, i - at, part.observation.bind(rows[i], 0));
            }
            return null;
          });
    }
    for (var job : executor.invokeAll(jobs)) job.get();
  }

  private final class Part {
    private final Observation observation = new Observation(variant);
    private final AgariOrder order = new AgariOrder(variant);
    private final double[] conditions = new double[inputs.size()];
    private final SpreadNet.Work spread = estimate.work();
    private final Worth.Work work = new Worth.Work();
    private final double[] information = new double[N * N];
    private final double[] loss = new double[N * N];
    private final List<Offer> offers = new ArrayList<>();

    void measure(Answers answers, int row, Observation o) {
      double[] value = answers.values(row);
      Order guard = order.of(o);
      int best = best(value, guard);
      var top = new float[N];
      var other = new float[N];
      Projection.normalized(answers, row, best, top);
      int rivals = 0;
      for (int a = 0; a < value.length; a++) {
        if (guard.allows(a) && o.representative(a) != o.representative(best)) rivals++;
      }
      if (rivals == 0) return;
      for (int a = 0; a < value.length; a++) {
        if (!guard.allows(a) || o.representative(a) == o.representative(best)) continue;
        Projection.normalized(answers, row, a, other);
        add(information, top, other, 1. / rivals);
      }
      inputs.read(o, Kind.of(o), 0, conditions);
      contest(answers, row, o, value, guard, estimate.deviation(conditions, spread), loss);
    }

    void price(Worth worth, Answers answers, int row, Observation o) {
      double[] value = answers.values(row);
      var guard = order.of(o);
      int best = best(value, guard);
      var allowed = new double[value.length];
      for (int a = 0; a < allowed.length; a++) allowed[a] = guard.allows(a) ? 1 : 0;
      var kind = Kind.of(o);
      double[] values = worth.of(answers, row, o, kind, allowed, best, work);
      double total = 0;
      for (double x : values) total += worth.weight(x);
      if (total == 0) return;
      double cost = worth.cost(Worth.bin(o, kind));
      double height = worth.height(values);
      for (double v : values) {
        if (v > 0) offers.add(new Offer(worth.weight(v) / total * cost, height));
      }
    }
  }

  /** 表現の差の外積を重み付きで足す。 */
  private static void add(double[] m, float[] a, float[] b, double w) {
    for (int i = 0; i < N; i++) {
      double x = w * (a[i] - b[i]);
      int at = i * N;
      for (int j = 0; j < N; j++) m[at + j] += x * (a[j] - b[j]);
    }
  }

  /**
   * 1つの判断の、価値の誤差で失う分の2階微分を足す。ツモ切りか手出しかだけが違う手は1つに数える。
   *
   * @param deviation 局面の結果の標準偏差。価値の誤差も、失う分も、これに比例する
   */
  private void contest(
      Answers answers,
      int row,
      Observation o,
      double[] value,
      Order guard,
      double deviation,
      double[] loss) {
    double error = settings.error() * deviation;
    if (!Double.isFinite(error))
      throw new IllegalStateException("Nonfinite contest error: " + error);
    var rows = new int[value.length];
    int n = 0;
    double best = value[best(value, guard)];
    for (int a = 0; a < value.length; a++) {
      if (!guard.allows(a) || best - value[a] > REACH * error) continue;
      boolean first = true;
      for (int k = 0; k < n; k++) first &= o.representative(a) != o.representative(rows[k]);
      if (first) rows[n++] = a;
    }
    if (n < 2) return;
    var gaps = new double[n];
    for (int k = 0; k < n; k++) gaps[k] = (best - value[rows[k]]) / error;
    double[][] weights = contest(gaps);
    var h = new float[n][N];
    for (int k = 0; k < n; k++) Projection.normalized(answers, row, rows[k], h[k]);
    for (int i = 0; i < n; i++)
      for (int j = 0; j < i; j++)
        if (weights[i][j] > 1e-4) add(loss, h[i], h[j], deviation * weights[i][j]);
  }

  /**
   * 手 i と j の組ごとの、誤差を含めた価値で2手が最善を争う確率密度 ∫ φ_i φ_j ΠΦ_k。2手だけで互角の時を1とする。
   *
   * @param gaps 最善の手との価値の差。2手の差の誤差の標準偏差を1とする
   * @return i > j の所だけに値を持つ表
   */
  static double[][] contest(double[] gaps) {
    int n = gaps.length;
    var weights = new double[n][n];
    var ratio = new double[n];
    for (double x = -REACH * Math.sqrt(2); x <= 6; x += GRID) {
      double whole = GRID / Math.sqrt(Math.PI);
      for (int k = 0; k < n; k++) {
        double z = x + gaps[k] * Math.sqrt(2);
        double below = below(z);
        whole *= below;
        ratio[k] = Math.exp(-z * z / 2) / below;
      }
      for (int i = 0; i < n; i++)
        for (int j = 0; j < i; j++) weights[i][j] += whole * ratio[i] * ratio[j];
    }
    return weights;
  }

  /** 標準正規分布で z より下の確率。 */
  static double below(double z) {
    double t = 1 / (1 + .2316419 * Math.abs(z));
    double tail =
        Math.exp(-z * z / 2)
            * .3989422804014327
            * t
            * (.319381530
                + t * (-.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    return z > 0 ? 1 - tail : tail;
  }

  private static int best(double[] value, Order guard) {
    int best = -1;
    for (int a = 0; a < value.length; a++)
      if (guard.allows(a) && (best < 0 || value[a] > value[best])) best = a;
    return best;
  }
}
