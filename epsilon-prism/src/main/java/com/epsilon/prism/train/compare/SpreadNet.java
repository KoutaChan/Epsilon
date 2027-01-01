package com.epsilon.prism.train.compare;

import com.epsilon.prism.train.run.BinaryFiles;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;
import java.util.Arrays;
import java.util.List;
import java.util.SplittableRandom;

/** 正の値の平均を、与えた条件から見積もる小さな回帰。ポアソン回帰の損失で、届いた順に学ぶ。 */
public final class SpreadNet {

  private static final int HIDDEN = 64;
  private static final int BATCH = 256;
  private static final double RATE = .005;
  private static final double FIRST_DECAY = .9;
  private static final double SECOND_DECAY = .999;
  private static final double EPSILON = 1e-8;

  /** 見積もりの対数の範囲。 */
  private static final double MIN_LOG = -6;

  private static final double MAX_LOG = 4;

  private final int inputs;

  /** 2 層目と出力の、重みの始まり。 */
  private final int upper;

  private final int output;

  private final double[] weights;
  private final double[] first;
  private final double[] second;
  private final double[] gradient;
  private final double[] upperGradient = new double[HIDDEN];
  private final double[] lowerGradient = new double[HIDDEN];
  private final Work work;
  private int steps;

  /** 1 スレッド分の作業領域。 */
  public static final class Work {
    private final double[] input;
    private final double[] lower = new double[HIDDEN + 1];
    private final double[] upper = new double[HIDDEN + 1];

    public Work(int inputs) {
      input = new double[inputs + 1];
      input[inputs] = 1;
      lower[HIDDEN] = 1;
      upper[HIDDEN] = 1;
    }
  }

  /**
   * 学ぶ 1 件。
   *
   * @param target 目標の値
   * @param scale 損失に掛ける倍率
   */
  public record Row(double[] input, double target, double scale) {}

  public SpreadNet(int inputs, long seed) {
    this.inputs = inputs;
    upper = (inputs + 1) * HIDDEN;
    output = upper + (HIDDEN + 1) * HIDDEN;
    int size = size(inputs);
    weights = new double[size];
    first = new double[size];
    second = new double[size];
    gradient = new double[size];
    work = new Work(inputs);
    initialize(new SplittableRandom(seed));
  }

  /** 定数に掛かる重みと出力の重みは 0 から始める。 */
  private void initialize(SplittableRandom random) {
    for (int i = 0; i < output; i++) {
      int columns = i < upper ? inputs : HIDDEN;
      int column = (i < upper ? i : i - upper) / HIDDEN;
      if (column < columns) weights[i] = random.nextGaussian() * Math.sqrt(2. / columns);
    }
  }

  private static int size(int inputs) {
    return (inputs + 1) * HIDDEN + (HIDDEN + 1) * HIDDEN + HIDDEN + 1;
  }

  /** 今の重みの写し。 */
  public double[] weights() {
    return weights.clone();
  }

  /**
   * 重み weights での見積もり。
   *
   * @param input 先頭から条件の数だけを読む
   */
  public double predict(double[] weights, double[] input, Work work) {
    System.arraycopy(input, 0, work.input, 0, inputs);
    layer(weights, 0, work.input, work.lower);
    layer(weights, upper, work.lower, work.upper);
    double sum = 0;
    for (int j = 0; j <= HIDDEN; j++) sum += weights[output + j] * work.upper[j];
    return Math.exp(Math.clamp(sum, MIN_LOG, MAX_LOG));
  }

  /** 今の重みでの見積もり。 */
  public double predict(double[] input) {
    return predict(weights, input, work);
  }

  private static void layer(double[] weights, int at, double[] in, double[] out) {
    Arrays.fill(out, 0, HIDDEN, 0);
    for (int i = 0; i < in.length; i++) {
      if (in[i] != 0) add(in[i], weights, at + i * HIDDEN, out, 0);
    }
    for (int j = 0; j < HIDDEN; j++) out[j] = Math.max(0, out[j]);
  }

  /** from の at からの 1 列を x 倍して、to の start からの列へ足す。 */
  private static void add(double x, double[] from, int at, double[] to, int start) {
    for (int j = 0; j < HIDDEN; j++) to[start + j] += x * from[at + j];
  }

  /** 届いた順に小分けにして、1 回ずつ学ぶ。 */
  public void learn(List<Row> rows) {
    for (int from = 0; from < rows.size(); from += BATCH) {
      List<Row> part = rows.subList(from, Math.min(rows.size(), from + BATCH));
      Arrays.fill(gradient, 0);
      for (Row row : part) backward(row.scale * (predict(row.input) - row.target));
      step(part.size());
    }
  }

  /** 直前の {@link #predict(double[])} の途中の値から、出力の対数の勾配 d を各重みへ足し込む。 */
  private void backward(double d) {
    double[] input = work.input;
    double[] low = work.lower;
    double[] high = work.upper;
    for (int j = 0; j <= HIDDEN; j++) gradient[output + j] += d * high[j];
    for (int j = 0; j < HIDDEN; j++) {
      upperGradient[j] = high[j] == 0 ? 0 : d * weights[output + j];
    }
    for (int i = 0; i <= HIDDEN; i++) {
      if (low[i] == 0) {
        if (i < HIDDEN) lowerGradient[i] = 0;
        continue;
      }
      int at = upper + i * HIDDEN;
      add(low[i], upperGradient, 0, gradient, at);
      if (i == HIDDEN) break;
      double sum = 0;
      for (int j = 0; j < HIDDEN; j++) sum += upperGradient[j] * weights[at + j];
      lowerGradient[i] = sum;
    }
    for (int i = 0; i <= inputs; i++) {
      if (input[i] != 0) add(input[i], lowerGradient, 0, gradient, i * HIDDEN);
    }
  }

  private void step(int rows) {
    steps++;
    double firstScale = 1 - Math.pow(FIRST_DECAY, steps);
    double secondScale = 1 - Math.pow(SECOND_DECAY, steps);
    for (int i = 0; i < weights.length; i++) {
      double g = gradient[i] / rows;
      first[i] = FIRST_DECAY * first[i] + (1 - FIRST_DECAY) * g;
      second[i] = SECOND_DECAY * second[i] + (1 - SECOND_DECAY) * g * g;
      weights[i] -= RATE * first[i] / firstScale / (Math.sqrt(second[i] / secondScale) + EPSILON);
    }
  }

  public void save(DataOutput out) throws IOException {
    check();
    out.writeInt(steps);
    for (double[] values : List.of(weights, first, second)) {
      for (double value : values) out.writeDouble(value);
    }
  }

  public void restore(DataInput in) throws IOException {
    steps = in.readInt();
    for (double[] values : List.of(weights, first, second)) {
      for (int i = 0; i < values.length; i++) values[i] = in.readDouble();
    }
    check();
  }

  private void check() throws IOException {
    boolean valid = steps >= 0;
    for (int i = 0; i < weights.length; i++) {
      valid &=
          Double.isFinite(weights[i])
              && Double.isFinite(first[i])
              && Double.isFinite(second[i])
              && second[i] >= 0;
    }
    BinaryFiles.require(valid, "The spread estimate holds invalid values");
  }
}
