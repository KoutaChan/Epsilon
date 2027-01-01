package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.types.DataType;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputFormat;

/** 遷移の表現から、局・席・牌をもう一度読む段。{@link TransitionAttention} だけを持つ。 */
final class CandidateReread extends Module {

  private final int fixedTokens;
  private final TransitionAttention attention;

  CandidateReread(PrismShape shape, InputFormat format) {
    fixedTokens = format.fixedTokens();
    attention = new TransitionAttention(this, shape, format.keys().codes(), false);
  }

  /**
   * 遷移の表現を更新する。
   *
   * @param transitions 遷移の表現 [遷移, H]（計算の型）
   * @param states 幹の出力の局・席・牌 [行, 局・席・牌, H]（計算の型）
   * @return [遷移, H]（計算の型）
   */
  NDArray forward(Context context, NetworkInputs inputs, NDArray transitions, NDArray states) {
    NDArray codes = inputs.get(Tensor.TRANSITION_CODE);
    return context.scoped(
        scope -> {
          NDArray attended =
              TransitionAttention.attend(
                  scope,
                  attention.queries(scope, transitions),
                  attention.memory(scope, states, null),
                  inputs.index().transitionRows(),
                  attention.codes(scope),
                  Context.span(codes, 0, fixedTokens).toType(DataType.INT32, false));
          return attention.residual(scope, transitions, attended);
        },
        transitions,
        states,
        codes);
  }

  void write(WeightWriter out) {
    attention.write(out);
  }
}
