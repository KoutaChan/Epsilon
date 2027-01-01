package com.epsilon.agent.eval;

/** リグレッションのアラートの種類。 */
public enum Signal {
  /** 王者との決闘で「悪い」が出た。 */
  CHAMPION_WORSE,
  /** 王者との決闘で「悪い」が、決めた回数以上続いている。続く間は決闘ごとに出す。 */
  WORSE_STREAK
}
