package com.epsilon.prism.train.collect;

import com.epsilon.prism.kernel.InferencePlan;
import java.util.Arrays;

/** 手の表現を、二乗平均が 1 になるように直してから縮める射影。 */
final class Projection {
  static final int INPUT = InferencePlan.HIDDEN;
  static final int RANK = InferencePlan.PROJECTED;

  /** 入力の列ごとに並べた係数 [INPUT][RANK]。 */
  final float[] packed = new float[INPUT * RANK];

  Projection(float[][] map) {
    for (int i = 0; i < INPUT; i++) {
      for (int k = 0; k < RANK; k++) {
        float value = map[i][k];
        if (!Float.isFinite(value))
          throw new IllegalArgumentException(
              "Nonfinite projection at " + i + ", " + k + ": " + value);
        packed[i * RANK + k] = value;
      }
    }
  }

  /** 推論で縮めた手はそのまま写す。縮めていない手は input を作業領域に使う。 */
  void apply(Answers answers, int row, int action, float[] input, float[] out) {
    if (answers.width(row) == RANK) {
      answers.candidate(row, action, out);
      return;
    }
    normalized(answers, row, action, input);
    Arrays.fill(out, 0);
    for (int i = 0; i < INPUT; i += 4) {
      for (int k = 0; k < RANK; k++) {
        int at = i * RANK + k;
        out[k] +=
            input[i] * packed[at]
                + input[i + 1] * packed[at + RANK]
                + input[i + 2] * packed[at + 2 * RANK]
                + input[i + 3] * packed[at + 3 * RANK];
      }
    }
  }

  static void normalized(Answers answers, int row, int action, float[] out) {
    answers.candidate(row, action, out);
    float square = 0;
    for (int i = 0; i < INPUT; i++) square += out[i] * out[i];
    if (!Float.isFinite(square))
      throw new IllegalStateException("Nonfinite squared norm: " + square);
    float scale = (float) (1 / Math.sqrt(square / INPUT + 1e-6));
    for (int i = 0; i < INPUT; i++) out[i] *= scale;
  }
}
