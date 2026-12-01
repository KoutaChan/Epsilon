package com.epsilon.classic.input;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationSchema.EventKind;
import com.epsilon.mahjong.action.Meld;

/** 入力のフィールドとルールベースの打ち手が共有する局のルール。判断の記録から打牌の直前のツモや鳴きを調べる。 */
public final class RoundRules {

  private RoundRules() {}

  /**
   * 打牌が巡目を進めるか。巡目は、ツモの後の打牌の数を席の数で割って切り捨てた値。チー・ポンの直後にその席が打つ牌（ツモの無い
   * 打牌）は数えない。
   *
   * @param o 判断の記録
   * @param event 打牌のイベントの番号
   * @return ツモの後の打牌なら true
   */
  public static boolean afterDraw(Observation o, int event) {
    int previous = event - 1;
    if (previous < 0
        || o.eventKind(previous) != EventKind.MELD
        || o.eventAuthor(previous) != o.eventAuthor(event)) {
      return true;
    }
    Meld.Type type = o.meld(previous).type();
    return type != Meld.Type.CHI && type != Meld.Type.PON;
  }
}
