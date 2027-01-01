package com.epsilon.prism.train.compare;

import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.rules.Variant;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;
import java.util.Arrays;
import java.util.List;

/**
 * 打ち比べた手の効用がどれだけ散らばるかを、局面の条件から見積もる。初めて使う比較が届くたびに学ぶ。
 *
 * <p>1 つの比較が持つ偶然の大きさは、点差や残りの局数によって数十倍も違う。同じ重みで学ぶと、散らばりの小さい局面の情報が、大きい局面の偶然に埋もれる。見積もった分散が大きいほど重みを下げて、これを防ぐ。条件は打ち比べる前に決まる物だけなので、重みを掛けても学ぶ価値は偏らない。
 */
public final class SpreadModel {

  /** 打ち比べた手の間の分散の、およその平均。見積もりはこの何倍かで表す。 */
  public static final double UNIT = .028;

  /** 重みが極端に大きくならないように、見積もりに足す分。 */
  public static final double FLOOR = .03;

  private final double[] utilities;
  private final SpreadInputs inputs;
  private final Observation observation;
  private final SpreadNet net;
  private final double[] input;

  /**
   * ある時点の見積もりの写し。どのスレッドからも読める。
   *
   * <p>値は、見積もった分散が {@link #UNIT} の何倍か。
   */
  public static final class Estimate {
    private final SpreadInputs inputs;
    private final SpreadNet net;
    private final double[] weights;

    private Estimate(SpreadInputs inputs, SpreadNet net) {
      this.inputs = inputs;
      this.net = net;
      weights = net.weights();
    }

    /** 1 スレッド分の作業領域。 */
    public SpreadNet.Work work() {
      return new SpreadNet.Work(inputs.size());
    }

    /**
     * @param input 先頭に {@link SpreadInputs#read} の並びを持つ列
     */
    public double spread(double[] input, SpreadNet.Work work) {
      return net.predict(weights, input, work);
    }

    /** 分散の見積もりから直した、効用の単位の標準偏差。 */
    public double deviation(double[] input, SpreadNet.Work work) {
      return Math.sqrt(UNIT * (spread(input, work) + FLOOR));
    }
  }

  /**
   * @param utilities 1 位から並べた順位の効用
   */
  public SpreadModel(Variant variant, double[] utilities, long seed) {
    this.utilities = utilities.clone();
    inputs = new SpreadInputs(variant);
    observation = new Observation(variant);
    net = new SpreadNet(inputs.size(), seed);
    input = new double[inputs.size()];
  }

  public synchronized Estimate estimate() {
    return new Estimate(inputs, net);
  }

  /** 打ち比べた手の効用の、不偏分散。 */
  public double variance(Comparison comparison) {
    int count = comparison.actions().length;
    double mean = 0;
    for (int i = 0; i < count; i++) mean += comparison.utility(i, utilities) / count;
    double squares = 0;
    for (int i = 0; i < count; i++) {
      double apart = comparison.utility(i, utilities) - mean;
      squares += apart * apart;
    }
    return squares / (count - 1);
  }

  /** 見積もった分散の power 乗に反比例する、平均が 1 の重み。 */
  public synchronized float[] weights(Comparison[] comparisons, double power) {
    var weights = new float[comparisons.length];
    if (power == 0) {
      Arrays.fill(weights, 1);
      return weights;
    }
    double sum = 0;
    for (int i = 0; i < weights.length; i++) {
      read(comparisons[i], input);
      weights[i] = (float) Math.pow(net.predict(input) + FLOOR, -power);
      sum += weights[i];
    }
    for (int i = 0; i < weights.length; i++) weights[i] *= (float) (weights.length / sum);
    return weights;
  }

  public synchronized void learn(List<Comparison> comparisons) {
    net.learn(
        comparisons.stream()
            .map(
                comparison -> {
                  var row = new double[inputs.size()];
                  read(comparison, row);
                  return new SpreadNet.Row(
                      row, variance(comparison) / UNIT, comparison.multiplier());
                })
            .toList());
  }

  private void read(Comparison comparison, double[] to) {
    inputs.read(
        observation.bind(comparison.observation(), 0), comparison.kind(), comparison.depth(), to);
  }

  public synchronized void save(DataOutput out) throws IOException {
    net.save(out);
  }

  public synchronized void restore(DataInput in) throws IOException {
    net.restore(in);
  }
}
