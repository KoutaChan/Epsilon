package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.nn.Parameter;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.InputSchema.ActionRole;
import java.util.List;

/**
 * 打牌でない手 a の、比べる手との価値の差 Δ。
 *
 * <pre>
 * u    = W·[N(e_a); N(e_base); h] + c + β_k + U_k·x_a
 * Δ(a) = w_k·silu(u) + b_k + v_k·x_a
 * e    = Σ_t softmax_t(B(t)/τ)·z_t
 * </pre>
 *
 * <p>k は手の種類（{@link #kind}）、h は局の状態、x_a は手の厳密な数値、B は打牌の値。e の和は、手なら手の遷移、手番の終わりに比べる相手なら行の全ての
 * 打牌の遷移について取る（{@link ComposedIndex}）。線形層の出力を計算の型に丸め、ほかは FP32 で計算する。
 */
final class GateValue extends Module {

  /** e の和の重みを決める softmax の温度 τ。 */
  static final float TEMPERATURE = .01f;

  private final double epsilon;
  private final Parameter norm;
  private final Parameter hidden;
  private final Parameter hiddenBias;
  private final Parameter kindOffset;
  private final Parameter exactProjection;
  private final Parameter output;
  private final Parameter outputBias;
  private final Parameter exactOutput;

  GateValue(PrismShape.Composed shape, InputFormat format) {
    int kinds = gates(format).size();
    int exacts = format.width(Tensor.ACTION_EXACT);
    int gate = shape.gate();
    epsilon = shape.epsilon();
    norm = gain("norm", shape.hidden());
    hidden = weight("hidden", gate, 3L * shape.hidden());
    hiddenBias = bias("hiddenBias", gate);
    kindOffset = zeros("kindOffset", kinds, gate);
    exactProjection = zeros("exactProjection", kinds, gate, exacts);
    output = zeros("output", kinds, gate);
    outputBias = zeros("outputBias", kinds);
    exactOutput = zeros("exactOutput", kinds, exacts);
  }

  /** Δ を出す手の役割。並びは、入力の形式の役割の順。 */
  private static List<ActionRole> gates(InputFormat format) {
    return format.roles().stream().filter(ActionRole::gate).toList();
  }

  /** Δ を出す手の役割の、種類の番号 k。 */
  static int kind(InputFormat format, ActionRole role) {
    int kind = gates(format).indexOf(role);
    if (kind < 0) throw new IllegalArgumentException("Not a gated action: " + role);
    return kind;
  }

  /**
   * Δ を計算する。
   *
   * @param transitions 遷移の表現 z [遷移, H]（計算の型）
   * @param discards 打牌の値 B [遷移]（FP32）
   * @param states 幹の出力の局・席・牌 [行, 局・席・牌, H]（計算の型）
   * @return Δ [ゲート]（FP32）
   */
  NDArray forward(
      Context context,
      NetworkInputs inputs,
      NDArray transitions,
      NDArray discards,
      NDArray states) {
    ComposedIndex index = inputs.index().composed;
    NDArray exacts = inputs.get(Tensor.ACTION_EXACT);
    return context.scoped(
        scope -> {
          NDArray full = scope.toFloat(transitions);
          NDArray round = Context.span(states, 0, 1).squeeze(1);
          NDArray input =
              NDArrays.concat(
                  new NDList(
                      scope.norm(index.chosen.mix(full, discards, TEMPERATURE), norm, epsilon),
                      scope.norm(index.base.mix(full, discards, TEMPERATURE), norm, epsilon),
                      NDArrays.gatherRows(round, index.gateRows())),
                  1);
          NDArray kinds = index.gateKinds();
          NDArray exact = NDArrays.gatherRows(exacts, index.gateActions());
          NDArray units =
              scope
                  .toFloat(scope.linear(input, hidden, hiddenBias))
                  .add(scope.gather(kindOffset, kinds))
                  .add(
                      scope
                          .gather(exactProjection, kinds)
                          .mul(exact.expandDims(1))
                          .sum(new int[] {2}));
          return Context.silu(units)
              .mul(scope.gather(output, kinds))
              .sum(new int[] {1})
              .add(scope.gather(outputBias, kinds))
              .add(exact.mul(scope.gather(exactOutput, kinds)).sum(new int[] {1}));
        },
        transitions,
        discards,
        states,
        exacts);
  }

  void write(WeightWriter out) {
    out.vector(norm);
    out.matrix(hidden);
    out.bias(hiddenBias);
    out.vector(kindOffset);
    out.vector(exactProjection);
    out.vector(output);
    out.vector(outputBias);
    out.vector(exactOutput);
  }
}
