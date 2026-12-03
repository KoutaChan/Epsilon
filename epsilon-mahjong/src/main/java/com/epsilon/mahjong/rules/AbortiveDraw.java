package com.epsilon.mahjong.rules;

import com.epsilon.mahjong.tile.Tiles;

/** 途中流局の種類。どれも親が連荘し、本場が 1 つ増える。 */
public enum AbortiveDraw {
  /** 九種九牌。誰も鳴き・暗槓・抜きをしていない第一ツモで、么九牌が 9 種以上あるとき。 */
  NINE_TERMINALS,
  FOUR_WINDS,
  /** 四家立直。4 人目の立直の宣言牌が通ったとき。 */
  FOUR_RIICHI,
  /** 四槓散了。2 人以上で槓が合わせて 4 つになり、その後の打牌が通ったとき。 */
  FOUR_KANS,
  /** 三家和。同じ打牌か加槓に 3 人がロンしたとき。 */
  TRIPLE_RON;

  /** 三家和のあるルールでは、ロンした人数がこの数になると途中流局になる。 */
  public static final int TRIPLE_RON_WINNERS = 3;

  /**
   * 打牌に誰もロンしなかったら起きる途中流局を返す。四風連打は、鳴き・槓・抜きで途切れていない第一巡で、全員の最初の打牌が同じ風の
   * とき。四家立直は、ほかの全員が立直しているときの宣言牌。四槓散了は、2 人以上の槓が合わせて 4 つになった後の打牌。ルールに無い
   * 途中流局は返さない。
   *
   * @param variant ルール
   * @param interruptions この打牌までの鳴き・暗槓・加槓・抜きの数
   * @param discards この打牌を含めた、全ての席の打牌の数
   * @param firstDiscards 席ごとの最初の打牌の種類（この打牌を含む。{@code interruptions} が 0 で {@code discards} が席の数のときだけ読む）
   * @param declaresRiichi この打牌が立直の宣言牌なら true
   * @param otherRiichi 打った席のほかに、立直している席の数
   * @param kans 成立した槓の数
   * @param mostKans 1 つの席が持つ槓の数の最大（{@code kans} が上限のときだけ読む）
   * @return 起きる途中流局。無ければ null
   */
  public static AbortiveDraw afterDiscard(
      Variant variant,
      int interruptions,
      int discards,
      int[] firstDiscards,
      boolean declaresRiichi,
      int otherRiichi,
      int kans,
      int mostKans) {
    int seats = variant.seats();
    if (variant.aborts(FOUR_WINDS)
        && interruptions == 0
        && discards == seats
        && sameWind(firstDiscards, seats)) {
      return FOUR_WINDS;
    }
    if (variant.aborts(FOUR_RIICHI) && declaresRiichi && otherRiichi == seats - 1) {
      return FOUR_RIICHI;
    }
    if (variant.aborts(FOUR_KANS) && kans == Variant.MAX_KANS && mostKans != kans) {
      return FOUR_KANS;
    }
    return null;
  }

  /** 全ての席の最初の打牌が同じ風なら true。 */
  private static boolean sameWind(int[] firstDiscards, int seats) {
    int wind = firstDiscards[0];
    if (Tiles.Group.of(wind) != Tiles.Group.WIND) {
      return false;
    }
    for (int seat = 1; seat < seats; seat++) {
      if (firstDiscards[seat] != wind) {
        return false;
      }
    }
    return true;
  }
}
