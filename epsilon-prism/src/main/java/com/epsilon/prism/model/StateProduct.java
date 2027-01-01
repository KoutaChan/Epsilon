package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.nn.Parameter;
import com.epsilon.prism.input.InputFormat;

/**
 * 遷移の表現に、局と席の状態との積を足す段。
 *
 * <pre>
 * [m; g]     = W_u·N(z) + b_u
 * [m_k; g_k] = W_s·y_k                   k は相手
 * z += W_d·Σ_k silu(m + m_k) ⊙ (g + g_k + W_c·[y_局; y_自分]) / √(相手の数)
 * </pre>
 *
 * <p>射影の出力を計算の型に丸め、積の和は FP32 で取って 1 回丸める。
 */
final class StateProduct extends Module {

  private final int width;

  /** 局と自分の席のトークンの数。相手の席がその後に続く。 */
  private final int own;

  private final int others;
  private final double epsilon;
  private final Parameter norm;
  private final Parameter up;
  private final Parameter upBias;
  private final Parameter state;
  private final Parameter seat;
  private final Parameter down;

  /**
   * @param width 掛け合わせる幅
   */
  StateProduct(PrismShape shape, InputFormat format, int width) {
    this.width = width;
    own = TokenType.SEAT.first(format) + 1;
    others = TokenType.TILE.first(format) - own;
    epsilon = shape.epsilon();
    int hidden = shape.hidden();
    norm = gain("norm", hidden);
    up = weight("up", 2L * width, hidden);
    upBias = bias("upBias", 2L * width);
    state = weight("state", width, (long) own * hidden);
    seat = weight("seat", 2L * width, hidden);
    down = zeros("down", hidden, width);
  }

  /**
   * 積を足す。
   *
   * @param transitions 遷移の表現 [遷移, H]（計算の型）
   * @param states 幹の出力の局・席・牌 [行, 局・席・牌, H]（計算の型）
   * @return [遷移, H]（計算の型）
   */
  NDArray add(Context context, NetworkInputs inputs, NDArray transitions, NDArray states) {
    NDArray rows = inputs.index().transitionRows();
    return context.scoped(
        scope -> {
          NDArray leading = Context.span(states, 0, own);
          NDArray joined = leading.reshape(leading.getShape().get(0), -1);
          NDArray common = scope.toFloat(scope.linear(joined, state, null)).expandDims(1);
          NDArray seats =
              scope.toFloat(scope.linear(Context.span(states, own, own + others), seat, null));
          NDArray shift = seats.get("..., :" + width);
          NDArray gain = seats.get("..., " + width + ":").add(common);
          NDArray parts =
              scope.toFloat(scope.linear(scope.norm(transitions, norm, epsilon), up, upBias));
          NDArray bent =
              Context.silu(
                  NDArrays.gatherRows(shift, rows)
                      .add(Context.span(parts, 0, width).expandDims(1)));
          NDArray scale =
              NDArrays.gatherRows(gain, rows)
                  .add(Context.span(parts, width, 2L * width).expandDims(1));
          NDArray mixed = bent.mul(scale).sum(new int[] {1}).mul((float) (1 / Math.sqrt(others)));
          return transitions.add(scope.linear(scope.toCompute(mixed), down, null));
        },
        transitions,
        states);
  }

  void write(WeightWriter out) {
    out.vector(norm);
    out.matrix(up);
    out.bias(upBias);
    out.matrix(state);
    out.matrix(seat);
    out.matrix(down);
  }
}
