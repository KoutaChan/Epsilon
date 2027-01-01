package com.epsilon.prism.train.compare;

import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.action.Action;

/** 比べる局面の種類。合法手の組で決まり、当てはまる最初の物になる。 */
public enum Kind {
  /** ツモ和了できる。 */
  TSUMO,
  /** ロンできる。 */
  RON,
  /** 立直できる。 */
  RIICHI,
  /** 鳴きか見送りを選ぶ。 */
  RESPONSE,
  /** 打牌だけを選ぶ。 */
  DISCARD,
  /** 槓や抜きなどもできる。 */
  OTHER;

  public static Kind of(Observation observation) {
    var types = new Action.Type[observation.legalActions()];
    for (int i = 0; i < types.length; i++) types[i] = observation.action(i).type();
    return of(types);
  }

  public static Kind of(Action.Type... legal) {
    boolean discards = true;
    boolean passes = false;
    boolean riichi = false;
    for (Action.Type type : legal) {
      switch (type) {
        case TSUMO_AGARI -> {
          return TSUMO;
        }
        case RON_AGARI -> {
          return RON;
        }
        case RIICHI_DAHAI -> riichi = true;
        case PASS -> passes = true;
        default -> {}
      }
      discards &= type == Action.Type.DAHAI;
    }
    if (riichi) return RIICHI;
    if (passes) return RESPONSE;
    return discards ? DISCARD : OTHER;
  }
}
