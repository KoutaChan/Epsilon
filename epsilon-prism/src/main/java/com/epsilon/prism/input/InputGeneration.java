package com.epsilon.prism.input;

import com.epsilon.mahjong.rules.RankUtility;

/** 入力の世代。どの列を書き、イベントと同じ牌の打牌をどう並べるかを決める。 */
public enum InputGeneration {

  /**
   * V2 と V3 のモデルが読む入力。
   *
   * <p>席のトークンに、副露から分かる値を書く。イベントの牌は、手牌と同じように色を並べ替えた番号で書く。同じ牌の手出しとツモ切りは、1 つの遷移を
   * 分け合う。
   */
  V2(RankUtility.TENHOU),

  /**
   * V4 のモデルが読む入力。
   *
   * <p>牌のトークンに、数字と色、全席の副露、打った後の手の事実を書く。遷移には、牌の状態と公開情報の組のコードを付ける。イベントの値は公開された時に
   * 決まり、後のイベントでは変わらない。同じ牌の手出しとツモ切りは、それぞれの遷移を持つ。
   */
  V4(RankUtility.AVERAGE_RANK);

  /** 和了で半荘が終わるときの効用の列に書く効用。学んだ報酬には依らない。 */
  final RankUtility utility;

  InputGeneration(RankUtility utility) {
    this.utility = utility;
  }
}
