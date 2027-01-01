package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.nn.Parameter;
import java.util.ArrayList;

/**
 * 遷移の価値 v。
 *
 * <pre>
 * x       = z / √(mean(z²) + ε)
 * y_0     = tanh(P·x + p)
 * y_{k+1} = y_k + ½·(O_k·tanh(I_k·y_k + i_k) + o_k)
 * v       = d·x + w·y_K
 * </pre>
 *
 * <p>全て FP32 で計算する。
 */
public final class TransitionValue extends Module {

  /** 隠れ層の幅。 */
  public static final int WIDTH = 64;

  /** 残差の段の数 K。 */
  public static final int BLOCKS = 2;

  /** 正規化で、二乗の平均に足す値。 */
  public static final double EPSILON = 1e-6;

  /** 残差に掛ける係数。 */
  public static final double RESIDUAL = .5;

  /** 最後に足す 2 つの読み出しの、初期値の広がりの倍率。どの遷移の価値も 0 の近くから始める。 */
  private static final double READOUT = .015;

  /** 線形層 W·x + b。 */
  private record Layer(Parameter weight, Parameter bias) {
    NDArray forward(Context context, NDArray input) {
      return context.linear(input, weight, bias);
    }

    /** 出力ごとの、入力の重みとバイアス [出力, 入力 + 1]。 */
    float[] rows() {
      float[] weights = WeightWriter.values(weight);
      float[] biases = WeightWriter.values(bias);
      int inputs = weights.length / biases.length;
      var rows = new float[weights.length + biases.length];
      for (int row = 0; row < biases.length; row++) {
        System.arraycopy(weights, row * inputs, rows, row * (inputs + 1), inputs);
        rows[row * (inputs + 1) + inputs] = biases[row];
      }
      return rows;
    }
  }

  private final Parameter direct;
  private final Layer projection;
  private final Layer[] inner = new Layer[BLOCKS];
  private final Layer[] outer = new Layer[BLOCKS];
  private final Parameter output;

  TransitionValue(PrismShape shape) {
    direct = readout("direct", shape.hidden(), READOUT);
    projection = layer("projection", shape.hidden());
    for (int block = 0; block < BLOCKS; block++) {
      inner[block] = layer("inner" + block, WIDTH);
      outer[block] = layer("outer" + block, WIDTH);
    }
    output = readout("output", WIDTH, READOUT);
  }

  private Layer layer(String name, int inputs) {
    return new Layer(weight(name, WIDTH, inputs), bias(name + "Bias", WIDTH));
  }

  /**
   * v を計算する。
   *
   * @param transitions 遷移の表現 z [遷移, H]（FP32）
   * @return v [遷移]（FP32）
   */
  NDArray forward(Context context, NDArray transitions) {
    var full = new Context(context.working(), transitions.getDataType());
    NDArray square = transitions.square().mean(new int[] {1}, true);
    NDArray input = transitions.div(square.add(EPSILON).sqrt());
    NDArray state = projection.forward(full, input).tanh();
    for (int block = 0; block < BLOCKS; block++) {
      NDArray change = outer[block].forward(full, inner[block].forward(full, state).tanh());
      state = state.add(change.mul(RESIDUAL));
    }
    return input.matMul(full.fp32(direct)).add(state.matMul(full.fp32(output)));
  }

  /** 重みを 1 つの配列に書く。行列は、出力ごとに、入力の重みの後にバイアスを置く。 */
  void write(WeightWriter out) {
    var parts = new ArrayList<float[]>();
    parts.add(WeightWriter.values(direct));
    parts.add(projection.rows());
    for (int block = 0; block < BLOCKS; block++) {
      parts.add(inner[block].rows());
      parts.add(outer[block].rows());
    }
    parts.add(WeightWriter.values(output));
    out.vector(parts.toArray(float[][]::new));
  }
}
