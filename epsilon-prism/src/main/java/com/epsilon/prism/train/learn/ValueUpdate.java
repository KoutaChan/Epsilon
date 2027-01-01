package com.epsilon.prism.train.learn;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import com.epsilon.prism.kernel.TrainingKernels;
import com.epsilon.prism.kernel.TrainingKernels.Element;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;

/** 打つ価値の重みと Adam の状態。偏りの項を持つ層は、{@link GradientAxes} が幹の行列でするのと同じく、入力の平均を引いた座標で進める。 */
final class ValueUpdate {
  /** 平均の、昔の値を残す割合の上限。 */
  private static final double KEEP = .99;

  record Columns(NDArray weights, NDArray gradient, NDArray centers) {}

  private final NDArray weights;
  private final NDArray gradient;
  private final NDArray first;
  private final NDArray second;

  /** 層ごとの入力の平均と、この歩で測っている合計。 */
  private final NDArray means;

  private final NDArray measured;

  /** 平均を測った歩の数と、この歩で測っている手の数。 */
  private long seen;

  private int measuring;

  /** 初めから進める状態を作る。 */
  ValueUpdate(NDManager owner, float[] weights) {
    this.weights = owner.create(weights);
    var shape = this.weights.getShape();
    gradient = owner.zeros(shape);
    first = owner.zeros(shape);
    second = owner.zeros(shape);
    means = owner.zeros(new Shape(ValueLayout.CENTERS));
    measured = owner.zeros(means.getShape());
  }

  void save(DataOutput out) throws IOException {
    out.writeLong(seen);
    StateColumn.VALUE_WEIGHTS.write(out, weights);
    StateColumn.FIRST_MOMENT.write(out, first);
    StateColumn.SECOND_MOMENT.write(out, second);
    StateColumn.VALUE_INPUT_MEANS.write(out, means);
  }

  void restore(DataInput in, long steps) throws IOException {
    long measurements = in.readLong();
    if (measurements < 0 || measurements > steps) {
      throw new IOException(
          "Invalid number of input measurements: " + measurements + " in " + steps);
    }
    StateColumn.VALUE_WEIGHTS.read(in, weights);
    StateColumn.FIRST_MOMENT.read(in, first);
    StateColumn.SECOND_MOMENT.read(in, second);
    StateColumn.VALUE_INPUT_MEANS.read(in, means);
    seen = measurements;
  }

  /**
   * 頭が読み書きする列。
   *
   * @param measured 入力の平均を測る手の数。測らない時は 0
   */
  Columns columns(int measured) {
    measuring += measured;
    return new Columns(weights, gradient, measured == 0 ? null : this.measured);
  }

  /**
   * 足した勾配で 1 歩進める。
   *
   * @param rate 学習率
   * @param offset 偏りの項の学習率の倍率
   */
  void step(TrainingKernels kernels, AdamStep adam, double rate, double offset) {
    if (measuring > 0) {
      double keep = Math.min(KEEP, seen / (seen + 1.));
      seen++;
      try (var part = measured.mul((1 - keep) / measuring)) {
        means.muli(keep).addi(part);
      }
      measured.muli(0);
      measuring = 0;
    }
    kernels.actorStep(
        adam.values(),
        (float) rate,
        (float) offset,
        new long[] {
          Addresses.device(weights, Element.FLOAT32),
          Addresses.device(gradient, Element.FLOAT32),
          Addresses.device(first, Element.FLOAT32),
          Addresses.device(second, Element.FLOAT32),
          Addresses.device(means, Element.FLOAT32)
        });
  }

  float[] weights() {
    return weights.toFloatArray();
  }
}
