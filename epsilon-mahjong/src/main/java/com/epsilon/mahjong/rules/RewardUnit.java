package com.epsilon.mahjong.rules;

/** 最終順位の報酬を表す単位。定数の名前はチェックポイントの model.json と Reviewer の解析結果に入るので、変えない。 */
public enum RewardUnit {
  /** 天鳳の段位 pt。 */
  TENHOU_PT,
  /** 順位。平均の順位より何位良いか。 */
  RANK,
  /** そのほかの順位点。 */
  POINTS
}
