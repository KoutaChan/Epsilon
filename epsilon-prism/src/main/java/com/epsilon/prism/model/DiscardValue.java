package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.nn.Parameter;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputFormat;

/**
 * 打牌の値 B(t) = w·silu(W·N(z_t) + c) + u·x_t。x_t は、遷移の打点などの厳密な数値。線形層の出力を計算の型に丸め、その後は FP32 で計算する。
 */
final class DiscardValue extends Module {

  private final double epsilon;
  private final Parameter norm;
  private final Parameter hidden;
  private final Parameter hiddenBias;
  private final Parameter output;
  private final Parameter exact;

  DiscardValue(PrismShape.Composed shape, InputFormat format) {
    epsilon = shape.epsilon();
    norm = gain("norm", shape.hidden());
    hidden = weight("hidden", shape.gate(), shape.hidden());
    hiddenBias = bias("hiddenBias", shape.gate());
    output = zeros("output", shape.gate());
    exact = zeros("exact", format.width(Tensor.DISCARD_EXACT));
  }

  /**
   * B を計算する。
   *
   * @param transitions 遷移の表現 z [遷移, H]（計算の型）
   * @return B [遷移]（FP32）
   */
  NDArray forward(Context context, NetworkInputs inputs, NDArray transitions) {
    NDArray exacts = inputs.get(Tensor.DISCARD_EXACT);
    return context.scoped(
        scope -> {
          NDArray normalized = scope.norm(transitions, norm, epsilon);
          NDArray units = scope.toFloat(scope.linear(normalized, hidden, hiddenBias));
          return Context.silu(units)
              .mul(scope.fp32(output))
              .sum(new int[] {1})
              .add(exacts.mul(scope.fp32(exact)).sum(new int[] {1}));
        },
        transitions,
        exacts);
  }

  void write(WeightWriter out) {
    out.vector(norm);
    out.matrix(hidden);
    out.bias(hiddenBias);
    out.vector(output);
    out.vector(exact);
  }
}
