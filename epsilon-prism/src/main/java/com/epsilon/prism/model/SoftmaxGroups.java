package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.types.Shape;
import java.util.Arrays;

/**
 * 遷移の組。組ごとに、遷移の価値の softmax を重みにして、遷移の値を足す。
 *
 * <p>遷移が 1 つの組は重みがちょうど 1 なので、値を直接読む。2 つ以上の組だけを、幅をそろえた表に詰めて足す。
 */
final class SoftmaxGroups {

  /** 遷移が 2 つ以上の組の数と、詰めた表の幅。 */
  private final int spread, width;

  /** 遷移が 1 つの組の遷移。その組が無ければ null。 */
  private final Staging.Section direct;

  /** 詰めた表 [組 × 幅] の遷移と、遷移がある所の印 [組, 幅]。その組が無ければ null。 */
  private final Staging.Section members, mask;

  /** 遷移が 1 つの組の後に 2 つ以上の組を並べた列での、各組の位置。片方の組だけなら null。 */
  private final Staging.Section order;

  private SoftmaxGroups(int[] transitions, int[] ends, int minimumWidth, Staging staging) {
    int count = ends.length, single = 0, widest = minimumWidth;
    for (int group = 0, start = 0; group < count; start = ends[group++]) {
      int length = ends[group] - start;
      if (length == 1) single++;
      widest = Math.max(widest, length);
    }
    spread = count - single;
    width = widest;
    long[] directs = new long[single], positions = new long[count];
    long[] packed = new long[spread * width];
    float[] present = new float[spread * width];
    int nextDirect = 0, nextSpread = 0;
    for (int group = 0, start = 0; group < count; start = ends[group++]) {
      int length = ends[group] - start;
      if (length == 1) {
        positions[group] = nextDirect;
        directs[nextDirect++] = transitions[start];
        continue;
      }
      positions[group] = single + nextSpread;
      int first = width * nextSpread++;
      Arrays.fill(packed, first, first + width, transitions[start]);
      for (int i = 0; i < length; i++) packed[first + i] = transitions[start + i];
      Arrays.fill(present, first, first + length, 1);
    }
    direct = single == 0 ? null : staging.add(directs, new Shape(single));
    members = spread == 0 ? null : staging.add(packed, new Shape(packed.length));
    mask = spread == 0 ? null : staging.add(present, new Shape(spread, width));
    order = single == 0 || spread == 0 ? null : staging.add(positions, new Shape(count));
  }

  /**
   * 組ごとに足した値を返す（FP32）。
   *
   * @param rows 遷移の値 [遷移, 幅]（FP32）
   * @param values 重みを決める遷移の価値 [遷移]（FP32）
   * @param temperature softmax の温度
   * @return [組, 幅]
   */
  NDArray mix(NDArray rows, NDArray values, float temperature) {
    NDArray single = direct == null ? null : NDArrays.gatherRows(rows, direct.array());
    if (spread == 0) return single;
    NDArray chosen = members.array();
    NDArray logits = NDArrays.gatherRows(values, chosen).reshape(spread, width).div(temperature);
    NDArray weights = NDArrays.maskedSoftmax(logits, mask.array(), 1).expandDims(2);
    NDArray packed = NDArrays.gatherRows(rows, chosen).reshape(spread, width, -1);
    NDArray mixed = packed.mul(weights).sum(new int[] {1});
    return single == null
        ? mixed
        : NDArrays.gatherRows(NDArrays.concat(new NDList(single, mixed), 0), order.array());
  }

  /** 組を順に足す。 */
  static final class Builder {

    private final int[] ends;
    private int[] transitions;
    private int groups, size;

    /**
     * @param count 組の数
     */
    Builder(int count) {
      ends = new int[count];
      transitions = new int[count];
    }

    /** first から続く length 個の遷移の組を足す。 */
    void add(int first, int length) {
      reserve(length);
      for (int i = 0; i < length; i++) transitions[size++] = first + i;
      ends[groups++] = size;
    }

    /** source の from から続く length 個の遷移の組を足す。 */
    void add(int[] source, int from, int length) {
      reserve(length);
      System.arraycopy(source, from, transitions, size, length);
      ends[groups++] = size += length;
    }

    private void reserve(int length) {
      if (length < 1) throw new IllegalArgumentException("empty transition group");
      if (size + length > transitions.length) {
        transitions = Arrays.copyOf(transitions, Math.max(size + length, 2 * transitions.length));
      }
    }

    /**
     * 組の表を staging に載せる。
     *
     * @param minimumWidth 詰めた表の幅の下限
     */
    SoftmaxGroups build(int minimumWidth, Staging staging) {
      if (groups != ends.length) {
        throw new IllegalStateException(groups + " of " + ends.length + " transition groups");
      }
      return new SoftmaxGroups(transitions, ends, minimumWidth, staging);
    }
  }
}
