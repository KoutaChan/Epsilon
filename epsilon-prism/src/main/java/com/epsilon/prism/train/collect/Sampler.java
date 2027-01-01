package com.epsilon.prism.train.collect;

import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.train.compare.SpreadInputs;
import com.epsilon.prism.train.compare.SpreadModel;
import com.epsilon.prism.train.compare.SpreadNet;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.SplittableRandom;

/**
 * 収集側で共有する、局面を選ぶための材料。対局の各スレッドが本筋の判断を預け、書き出す側が見積もりを作る。
 * 学習や推論の間も、判断を預けるスレッドは待たせない。
 */
final class Sampler {
  private static final int SAMPLES = 4096;
  private final Variant variant;
  private final WorthSettings settings;
  private final double balance;
  private final SpreadModel spread;
  private final SpreadNet known;

  private final double[][] clues = new double[SAMPLES][];
  private final double[] scales = new double[SAMPLES];
  private final double[] prices = new double[SAMPLES];
  private final double[] widths = new double[SAMPLES];
  private final double[] spent;
  private final double[] counts;
  private long seen;

  /** 本筋の判断から一様に取り出した、今の区間と 1 つ前の区間の観測。 */
  private long[][] decisions = new long[SAMPLES][];

  private long[][] earlier;
  private long decided;
  private long born;
  private long turned;
  private final SplittableRandom random;

  Sampler(Variant variant, WorthSettings settings, double balance, double[] utilities, long seed) {
    this.variant = variant;
    this.settings = settings;
    this.balance = balance;
    spread = new SpreadModel(variant, utilities, seed);
    known = new SpreadNet(new SpreadInputs(variant).size() + Ending.INPUTS, seed);
    random = new SplittableRandom(seed);
    spent = new double[Worth.bins(variant)];
    counts = new double[spent.length];
  }

  /** 終えた比較から、結果の散らばりと費用を学ぶ。 */
  void learn(List<Collected> done) {
    spread.learn(done.stream().map(Collected::comparison).toList());
    var targets = new ArrayList<SpreadNet.Row>(done.size());
    var o = new Observation(variant);
    for (var d : done) {
      var x = d.comparison();
      // 選ばれやすさは手がかりだけで決まるので、選ばれた比較だけから学んでも見積もりは偏らない。
      targets.add(new SpreadNet.Row(d.clues(), spread.variance(x) / SpreadModel.UNIT, 1));
      int at = (int) (seen++ % SAMPLES);
      clues[at] = d.clues();
      scales[at] = x.multiplier();
      widths[at] = x.actions().length - 1;
      prices[at] = d.cost() / widths[at];
      int bin = Worth.bin(o.bind(x.observation(), 0), x.kind());
      spent[bin] += prices[at];
      counts[bin]++;
    }
    known.learn(targets);
  }

  /** 局が終わった後に選ぶ見積もり。材料が足りない間は null。 */
  LateSelection late() {
    return seen < SAMPLES
        ? null
        : new LateSelection(
            known, spread.estimate(), balance, settings.row(), clues, prices, widths, scales);
  }

  /** 本筋の判断を1つ預かる。前に区切った後の全ての判断が、同じ確率で残る。 */
  synchronized void offer(long[] words) {
    if (born == 0) born = turned = System.nanoTime();
    long at = decided < decisions.length ? decided : random.nextLong(decided + 1);
    decided++;
    if (at < decisions.length) decisions[(int) at] = words;
  }

  double trust(int version) {
    return settings.trust()
        * Math.clamp((version - settings.begin()) / (double) settings.ramp(), 0., 1.);
  }

  /** version の方策で見積もりを使う段階に入り、材料もそろったか。 */
  synchronized boolean ready(int version) {
    return trust(version) > 0
        && seen >= SAMPLES
        && (earlier != null || decided >= decisions.length);
  }

  /**
   * 同じ方策のままでも、見積もりを作り直す時が来たか。始めてからの時間が、前に区切った時の2倍になるごとに来る。
   *
   * <p>打ち始めは、どの卓も同じ局の同じ頃を打っていて、終わった枝も短い物に偏る。そこから作った見積もりを使い続けないようにする。
   */
  synchronized boolean due() {
    return decided >= decisions.length && System.nanoTime() - born >= 2 * (turned - born);
  }

  /** 見積もりに使う判断。区切る時が来ていれば、次の区間を始める。 */
  private long[][] played() {
    if (decided < decisions.length) return earlier;
    var played = decisions;
    if (due()) {
      earlier = played;
      decisions = new long[played.length][];
      decided = 0;
      turned = System.nanoTime();
      return played;
    }
    return played.clone();
  }

  /** version の方策で使う見積もり。まだ任せない間と、材料が足りない間は null。 */
  Worth prepare(int version, Inference network) throws Exception {
    double trust = trust(version);
    long[][] played;
    synchronized (this) {
      if (!ready(version)) return null;
      played = played();
    }

    double mean = Arrays.stream(spent).sum() / Math.max(1, Arrays.stream(counts).sum());
    var costs = new double[spent.length];
    for (int i = 0; i < costs.length; i++) costs[i] = (spent[i] + 20 * mean) / (counts[i] + 20);
    return new WorthFit(variant, settings, spread.estimate()).fit(network, played, costs, trust);
  }
}
