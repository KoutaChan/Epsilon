package com.epsilon.prism.train.collect;

import java.nio.FloatBuffer;
import java.util.Arrays;

/** 判断ごとに手の価値、続けて学習席なら手の表現を並べる。次の推論で領域を使い回す。 */
final class Answers {
  private float[] values = new float[0];

  /** 行ごとの、始まりと、手の数と、候補の表現の幅。 */
  private int[] starts = new int[0];

  private int[] actions = new int[0];
  private int[] widths = new int[0];

  private int rows;
  private int used;

  /** 前の答えを消して、count 行を受け取れるようにする。 */
  void clear(int count) {
    if (starts.length < count) {
      starts = new int[count];
      actions = new int[count];
      widths = new int[count];
    }
    rows = count;
    used = 0;
  }

  /** row 行目に、手の数 count と候補の表現の幅 width の場所を取り、その始まりを返す。 */
  private int reserve(int row, int count, int width) {
    int start = used;
    used += count * (1 + width);
    if (values.length < used) values = Arrays.copyOf(values, Math.max(used, 2 * values.length));
    starts[row] = start;
    actions[row] = count;
    widths[row] = width;
    return start;
  }

  /**
   * row 行目の答えを写す。
   *
   * @param head from の中の、手ごとの価値の始まり
   * @param candidates from の中の、手ごとの候補の表現の始まり
   * @param width 候補の表現の幅。無ければ0
   */
  void put(int row, int count, FloatBuffer from, int head, int candidates, int width) {
    int at = reserve(row, count, width);
    from.get(head, values, at, count);
    from.get(candidates, values, at + count, count * width);
  }

  /** from の first 行目からの rows 行を写す。 */
  void copy(Answers from, int first, int count) {
    clear(count);
    for (int i = 0; i < count; i++) {
      int row = first + i;
      int at = reserve(i, from.actions[row], from.widths[row]);
      System.arraycopy(from.values, from.starts[row], values, at, used - at);
    }
  }

  int rows() {
    return rows;
  }

  /** row 行目の候補の表現の幅。無ければ0。 */
  int width(int row) {
    return widths[row];
  }

  /** 合法手の順に並べた価値。 */
  double[] values(int row) {
    var result = new double[actions[row]];
    read(row, result);
    return result;
  }

  /** 合法手の数と同じ長さの配列に価値を写す。 */
  void read(int row, double[] result) {
    for (int a = 0; a < result.length; a++) {
      result[a] = values[starts[row] + a];
      if (!Double.isFinite(result[a]))
        throw new IllegalStateException("Nonfinite value for action " + a + ": " + result[a]);
    }
  }

  /** row 行目の手 action の候補の表現を、同じ長さの out へ写す。 */
  void candidate(int row, int action, float[] out) {
    int width = widths[row];
    int at = starts[row] + actions[row] + action * width;
    System.arraycopy(values, at, out, 0, width);
  }
}
