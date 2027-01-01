package com.epsilon.prism.train.learn;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import com.epsilon.prism.train.compare.Finish;
import java.util.Arrays;

/** 1 本のネットワークの、初めて読んだ比較と読み直した比較の成績。 */
final class Statistics {
  /** FP32 の和が大きくなりすぎる前に FP64 へ移す間隔。 */
  private static final int FOLD = 256;

  private static final int STATS = 3 + Finish.QUESTIONS;

  /** 全てのネットワークの和を取ってから、件数と重みで割る。 */
  static final class Total {
    private final long[] counts = new long[2];
    private final double[] sums = new double[2 * STATS];
    private double finishWeight;

    Report report() {
      double[] losses = new double[Finish.QUESTIONS];
      for (int i = 0; i < losses.length; i++) {
        losses[i] = -(sums[3 + i] + sums[STATS + 3 + i]) / Math.max(1, finishWeight);
      }
      return new Report(scores(0), scores(1), Arrays.stream(losses).boxed().toList());
    }

    private Report.Scores scores(int group) {
      int at = group * STATS;
      long n = Math.max(1, counts[group]);
      return new Report.Scores(counts[group], sums[at] / n, sums[at + 1] / n, sums[at + 2] / n);
    }
  }

  final NDArray sums;
  private final NDArray totals;
  private long fresh;
  private long reused;
  private double finishWeight;

  Statistics(NDManager owner) {
    sums = owner.zeros(new Shape(2, STATS));
    totals = owner.zeros(sums.getShape(), DataType.FLOAT64);
  }

  void count(int rows, int first, double weight) {
    fresh += first;
    reused += rows - first;
    finishWeight += weight;
  }

  void advance(long time) {
    if (time % FOLD == 0) fold();
  }

  private void fold() {
    try (var part = sums.toType(DataType.FLOAT64, false)) {
      totals.addi(part);
    }
    sums.muli(0);
  }

  void collect(Total total) {
    fold();
    var values = totals.toDoubleArray();
    for (int i = 0; i < values.length; i++) {
      if (!Double.isFinite(values[i])) {
        throw new IllegalStateException("Nonfinite training statistic " + i + ": " + values[i]);
      }
      total.sums[i] += values[i];
    }
    total.counts[0] += fresh;
    total.counts[1] += reused;
    total.finishWeight += finishWeight;
    clear();
  }

  void clear() {
    totals.muli(0);
    sums.muli(0);
    fresh = 0;
    reused = 0;
    finishWeight = 0;
  }
}
