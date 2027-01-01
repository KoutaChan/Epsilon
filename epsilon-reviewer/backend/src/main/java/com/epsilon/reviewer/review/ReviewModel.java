package com.epsilon.reviewer.review;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.policy.Evaluation;
import com.epsilon.mahjong.rules.Variant;

/** 判断を評価するモデル。評価は同時に頼んでよい。モデルの開き方や貸し借りは、このインターフェースの外で扱う。 */
public interface ReviewModel {
  /** モデルが読む牌譜のルール。 */
  Variant variant();

  /** 損失から表示する確率を作るときの温度（正の値）。手の価値を返さないモデルでは null。 */
  Double temperature();

  /** 手の価値を返すか。返さないモデルの評価は確率だけを持つ。 */
  default boolean valued() {
    return temperature() != null;
  }

  /** 1 つの判断を評価する。渡す O は呼び出しの間だけ有効。 */
  Evaluation evaluate(Observation observation);
}
