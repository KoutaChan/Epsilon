package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.nn.Parameter;

/** 幹の最後の RMSNorm。局・席・牌のトークンに掛ける。 */
final class FinalNorm extends Module {

  private final Parameter gain;

  /** 牌だけのゲイン。無ければ null。 */
  private final Parameter tileGain;

  private final int contextTokens;
  private final double epsilon;

  /** 全てのトークンが同じゲインを使う。 */
  FinalNorm(PrismShape shape) {
    contextTokens = 0;
    epsilon = shape.epsilon();
    gain = gain("gain", shape.hidden());
    tileGain = null;
  }

  /** 先頭の contextTokens 個の局と席、残りの牌が、別々のゲインを使う。 */
  FinalNorm(PrismShape shape, int contextTokens) {
    this.contextTokens = contextTokens;
    epsilon = shape.epsilon();
    gain = gain("contextGain", shape.hidden());
    tileGain = gain("tileGain", shape.hidden());
  }

  NDArray forward(Context context, NDArray tokens) {
    if (tileGain == null) return context.norm(tokens, gain, epsilon);
    long count = tokens.getShape().get(1);
    return NDArrays.concat(
        new NDList(
            context.norm(Context.span(tokens, 0, contextTokens), gain, epsilon),
            context.norm(Context.span(tokens, contextTokens, count), tileGain, epsilon)),
        1);
  }

  void write(WeightWriter out) {
    out.vector(gain);
    if (tileGain != null) out.vector(tileGain);
  }
}
