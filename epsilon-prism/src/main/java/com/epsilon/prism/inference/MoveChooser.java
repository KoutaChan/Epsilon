package com.epsilon.prism.inference;

import com.epsilon.agent.observe.Observation;
import com.epsilon.prism.core.AgariOrder;
import com.epsilon.prism.core.Greedy;
import com.epsilon.prism.inference.PolicyCheckpoint.AgariMode;
import com.epsilon.prism.input.InputFormat;

/**
 * 手ごとの価値から、打つ手を選ぶ。価値が最大の手を打つ。
 *
 * <p>方策の指定に従って、半荘が終わる和了の価値を {@link AgariOrder} の順序に合わせてから選ぶ。手出しとツモ切りに同じ価値を付ける
 * モデルでは、選んだ牌をツモ切りできるならツモ切りにする。
 *
 * <p>同時に使えるのは 1 つのスレッドだけ。
 */
final class MoveChooser {

  private final boolean separateDiscards;
  private final AgariOrder agariOrder;

  MoveChooser(InputFormat format) {
    separateDiscards = format.separateDiscards();
    agariOrder = new AgariOrder(format.variant());
  }

  /**
   * 打つ手を選ぶ。
   *
   * @param values 手ごとの価値。順序に合わせて書き換えることがある
   * @return 手の番号
   * @throws IllegalStateException 有限でない価値があるとき
   */
  int choose(Observation o, float[] values, AgariMode mode) {
    for (float value : values) {
      if (!Float.isFinite(value)) {
        throw new IllegalStateException("The network returned a value of " + value);
      }
    }
    if (mode == AgariMode.CERTIFIED) agariOrder.of(o).clamp(values);
    int chosen = Greedy.argmax(values);
    return separateDiscards ? chosen : Greedy.tsumogiri(o, chosen);
  }
}
