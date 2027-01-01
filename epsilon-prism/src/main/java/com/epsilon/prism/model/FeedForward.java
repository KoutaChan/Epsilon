package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.nn.Parameter;

/** x + W_d·silu(W_u·N(x) + b_u) + b_d を計算する FFN。N は RMSNorm。 */
record FeedForward(
    Parameter norm,
    Parameter up,
    Parameter upBias,
    Parameter down,
    Parameter downBias,
    double epsilon) {

  NDArray add(Context context, NDArray input) {
    NDArray hidden = Context.silu(context.linear(context.norm(input, norm, epsilon), up, upBias));
    return input.add(context.linear(hidden, down, downBias));
  }

  void write(WeightWriter out) {
    out.vector(norm);
    out.matrix(up);
    out.bias(upBias);
    out.matrix(down);
    out.bias(downBias);
  }
}
