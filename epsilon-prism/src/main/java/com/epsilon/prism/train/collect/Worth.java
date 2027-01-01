package com.epsilon.prism.train.collect;

import static com.epsilon.prism.train.collect.Projection.INPUT;
import static com.epsilon.prism.train.collect.Projection.RANK;

import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.score.RiichiState;
import com.epsilon.prism.train.compare.Kind;

/**
 * 比較1件の値打ち。打つ手の誤りの損を、費用1あたりどれだけ減らすかを、結果を見る前に見積もる。1つの方策に1つ作り、打っている間は変わらない。
 *
 * <p>候補の表現の上の線形モデルで考える。価値の誤差は、局面の結果の標準偏差 σ に比例する。だから価値も結果も σ で割って考え、比較は、2手の表現の差 d の向きの価値を分散1の偶然つきで1回測ると見る。これまでの情報の合計を
 * M、価値の近い上位の手の間の表現の差の外積を σ 倍して足した物を A とすると、損は tr(M⁻¹A) に比例し、比較1件を足した時に減る量は dᵀM⁻¹AM⁻¹d になる。M⁻¹AM⁻¹
 * の大きい方から {@link Projection#RANK} 個の固有ベクトルだけを使う。
 */
final class Worth {
  final Projection projection;

  /** 区分ごとの、比較1件の費用の見込み。 */
  private final double[] costs;

  private final WorthSettings settings;

  /** この方策で値打ちに任せる割合と、確率に掛ける倍率。 */
  final double trust;

  private final double rate;

  /** 1スレッド分の途中の値。 */
  static final class Work {
    private final float[] input = new float[INPUT];
    private final float[] base = new float[RANK];
    private final float[] sum = new float[RANK];
  }

  /**
   * @param map 入力の列ごとに並べた射影の係数 [INPUT][RANK]
   */
  Worth(float[][] map, double[] costs, WorthSettings settings, double trust, double rate) {
    this(new Projection(map), costs, settings, trust, rate);
  }

  private Worth(
      Projection projection, double[] costs, WorthSettings settings, double trust, double rate) {
    this.projection = projection;
    this.costs = costs;
    this.settings = settings;
    this.trust = trust;
    this.rate = rate;
  }

  /** 同じ見積もりで、確率の倍率だけを替えた写し。 */
  Worth with(double rate) {
    return new Worth(projection, costs, settings, trust, rate);
  }

  static int bins(Variant variant) {
    return Kind.values().length * 2 * variant.maxDrawsPerSeat();
  }

  /** 費用を見積もる区分。種類・他家の立直の有無・残りの巡数で分ける。 */
  static int bin(Observation o, Kind kind) {
    int seats = o.variant().seats();
    int turns = o.variant().maxDrawsPerSeat();
    boolean threatened = false;
    for (int seat = 1; seat < seats; seat++) threatened |= o.riichi(seat) != RiichiState.NONE;
    return (kind.ordinal() * 2 + (threatened ? 1 : 0)) * turns
        + Math.min(turns - 1, o.remainingWall() / seats);
  }

  double cost(int bin) {
    return costs[bin] + settings.row();
  }

  /**
   * base の手と比べる時の、手ごとの値打ち。打てない手、base、base とツモ切りか手出しかだけが違う手は0。
   *
   * @param row この局面の答えの行。候補の表現のままでも、{@link #projection} で縮めてあってもよい
   * @param o この局面の観測
   * @param p 手ごとの確率。0なら打てない
   */
  double[] of(Answers answers, int row, Observation o, Kind kind, double[] p, int base, Work work) {
    projection.apply(answers, row, base, work.input, work.base);
    double cost = cost(bin(o, kind));
    var result = new double[p.length];
    for (int a = 0; a < p.length; a++) {
      if (a == base || p[a] == 0 || o.representative(a) == o.representative(base)) continue;
      projection.apply(answers, row, a, work.input, work.sum);
      float square = 0;
      for (int k = 0; k < RANK; k++) {
        float d = work.sum[k] - work.base[k];
        square += d * d;
      }
      result[a] = square / cost;
      // 差の二乗和が非有限なら、費用で割った値も必ず非有限になる。
      if (!Double.isFinite(result[a]))
        throw new IllegalStateException("Nonfinite worth for action " + a + ": " + result[a]);
    }
    return result;
  }

  /** 値打ち worth に応じて相手の手を1つ選ぶ。coin は0以上1未満。選べる手が無ければ -1。 */
  int rival(double[] worth, double coin) {
    double total = 0;
    for (double v : worth) total += weight(v);
    if (!(total > 0)) return -1;
    double left = coin * total;
    int last = -1;
    for (int a = 0; a < worth.length; a++) {
      if (worth[a] <= 0) continue;
      last = a;
      if ((left -= weight(worth[a])) < 0) break;
    }
    return last;
  }

  /** 相手の手を選ぶ時の重み。 */
  double weight(double worth) {
    return worth > 0 ? Math.pow(worth, settings.power()) : 0;
  }

  /** 比較を行う確率。 */
  double share(double[] worth) {
    return Math.min(1, rate * height(worth));
  }

  /**
   * 比較を行う確率が比例する値。相手になりうる手の重みの平均。
   *
   * <p>値打ちの基準の情報は、どの判断でも相手を一様に選んで1回ずつ比べた時の物なので、手の多い局面の1組あたりの値打ちは、その分だけ大きく出る。だから足さずに平均を取る。
   */
  double height(double[] worth) {
    double sum = 0;
    int rivals = 0;
    for (double v : worth) {
      sum += weight(v);
      if (v > 0) rivals++;
    }
    return sum / rivals;
  }
}
