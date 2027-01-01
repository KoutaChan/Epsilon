package com.epsilon.agent.play;

import com.epsilon.mahjong.engine.Decisions;
import com.epsilon.mahjong.engine.RoundEnd;

/**
 * 半荘ごとの処理。半荘を進めるスレッドが呼ぶ。判断のたびに別のスレッドへ移ることがあるが、同時に呼ぶのは 1 つだけ。
 * 局面と判断は呼び出しの間だけ有効で、書き換えない。
 */
public interface RunHooks {

  RunHooks NONE = new RunHooks() {};

  /** 判断の時点の始めに、問い合わせを作る前に呼ぶ。 */
  default void boundary(Run run) {}

  /** 全席の手を選んだ後、エンジンを進める前に呼ぶ。chosen は判断ごとに選んだ合法手の位置。 */
  default void decided(Run run, Decisions decisions, int[] chosen) {}

  /** 局末の局面のまま、次局を配る前に呼ぶ。半荘が終わる局でも呼ぶ。 */
  default void roundEnded(Run run, RoundEnd end, boolean gameEnded) {}
}
