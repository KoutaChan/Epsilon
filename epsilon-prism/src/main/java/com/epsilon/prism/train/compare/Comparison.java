package com.epsilon.prism.train.compare;

import java.nio.ByteBuffer;
import java.util.function.IntUnaryOperator;

/**
 * 1 つの局面で、いくつかの手を同じ牌山と同じ乱数で局の終わりまで打ち比べた結果。
 *
 * @param observation 手番の席の観測
 * @param legal 合法手の数
 * @param events 公開イベントの数
 * @param kind 局面の種類
 * @param depth 自己対戦の本筋の局面なら 0。打ち比べの途中の局面なら、そこまでに分かれた回数
 * @param multiplier 損失に掛ける倍率。結果を見て選んだ比較で、選ばれやすさの偏りを打ち消す
 * @param actions 打ち比べた合法手の番号。先頭が本筋で選んだ手
 * @param ranks 最終順位の確率 [手][順位] を 1 位から並べた列
 * @param finishes 局の終わり方 [手][問い]（{@link Finish}）を並べた列
 */
public record Comparison(
    long[] observation,
    int legal,
    int events,
    Kind kind,
    int depth,
    float multiplier,
    byte[] actions,
    float[] ranks,
    byte[] finishes) {

  /** {@link #writeFields} が書くバイト数。 */
  static final int FIELDS = 13;

  /** {@link #writeFields} の中の、手の数の位置。 */
  static final int ACTIONS = 8;

  private static final Kind[] KINDS = Kind.values();

  public Comparison {
    if (actions.length < 2
        || actions.length > legal
        || ranks.length % actions.length != 0
        || finishes.length != Finish.QUESTIONS * actions.length) {
      throw new IllegalArgumentException(
          "Invalid comparison of " + actions.length + " actions out of " + legal);
    }
  }

  /** 合法手 action を打ち比べたか。 */
  public boolean compares(int action) {
    for (byte compared : actions) {
      if (action == compared) return true;
    }
    return false;
  }

  /**
   * 合法手を legal 手に絞った時の写し。
   *
   * @param place 打ち比べた手の、新しい番号
   */
  public Comparison select(int legal, IntUnaryOperator place) {
    var moved = new byte[actions.length];
    for (int i = 0; i < moved.length; i++) moved[i] = (byte) place.applyAsInt(actions[i]);
    return new Comparison(
        observation, legal, events, kind, depth, multiplier, moved, ranks, finishes);
  }

  /** 打ち比べた i 番目の手の、効用の期待値。 */
  public double utility(int i, double[] utilities) {
    double sum = 0;
    for (int rank = 0; rank < utilities.length; rank++) {
      sum += utilities[rank] * ranks[utilities.length * i + rank];
    }
    return sum;
  }

  int bytes() {
    return FIELDS + Long.BYTES * observation.length + resultBytes(actions.length, seats());
  }

  int seats() {
    return ranks.length / actions.length;
  }

  /** 1 行の後ろに続く、手ごとの結果のバイト数。 */
  static int resultBytes(int actions, int seats) {
    return actions * (1 + Float.BYTES * seats + Finish.QUESTIONS);
  }

  void writeFields(ByteBuffer out) {
    out.putShort((short) observation.length)
        .putShort((short) legal)
        .putShort((short) events)
        .put((byte) kind.ordinal())
        .put((byte) depth)
        .put((byte) actions.length)
        .putFloat(multiplier);
  }

  void writeResults(ByteBuffer out) {
    out.put(actions);
    for (float probability : ranks) out.putFloat(probability);
    out.put(finishes);
  }

  /** 固定の欄、観測、結果の順に並んだ 1 行を読む。 */
  public static Comparison read(ByteBuffer in, int seats) {
    var observation = new long[in.getShort()];
    int legal = in.getShort();
    int events = in.getShort();
    Kind kind = KINDS[in.get()];
    int depth = in.get();
    var actions = new byte[in.get()];
    float multiplier = in.getFloat();
    for (int i = 0; i < observation.length; i++) observation[i] = in.getLong();
    in.get(actions);
    var ranks = new float[seats * actions.length];
    for (int i = 0; i < ranks.length; i++) ranks[i] = in.getFloat();
    var finishes = new byte[Finish.QUESTIONS * actions.length];
    in.get(finishes);
    return new Comparison(
        observation, legal, events, kind, depth, multiplier, actions, ranks, finishes);
  }
}
