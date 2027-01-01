package com.epsilon.prism.core;

import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.action.Action;

/** 手ごとの価値から、打つ手を選ぶ決まり。 */
public final class Greedy {

  private Greedy() {}

  /** 価値が最大の手を選ぶ。同点なら番号の小さい手にする。 */
  public static int argmax(float[] values) {
    int best = 0;
    for (int action = 1; action < values.length; action++) {
      if (values[action] > values[best]) best = action;
    }
    return best;
  }

  /**
   * 選んだ打牌と同じ牌をツモ切りできるなら、ツモ切りに替える。手出しとツモ切りに同じ価値しか付けないネットワークで使う。
   *
   * @param o 判断の記録
   * @param chosen 選んだ手の番号
   * @return 打つ手の番号
   */
  public static int tsumogiri(Observation o, int chosen) {
    Action action = o.action(chosen);
    for (int other = 0; other < o.legalActions(); other++) {
      Action twin = o.action(other);
      if (Observation.twins(action, twin) && twin.selection().tsumogiri()) return other;
    }
    return chosen;
  }
}
