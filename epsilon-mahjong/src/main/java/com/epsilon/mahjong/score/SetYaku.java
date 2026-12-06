package com.epsilon.mahjong.score;

import com.epsilon.mahjong.shape.HandShape;
import com.epsilon.mahjong.tile.Tiles;
import java.util.Arrays;
import java.util.stream.IntStream;

/**
 * 面子の集合から決まる役の判定の部品。和了の採点（{@link HandScorer}）と、公開した面子から見てまだ作れる役（{@link MeldYaku}）が使う。
 * 刻子は種類の集合、順子は先頭の牌の種類の集合で持つ。
 */
public final class SetYaku {
  private SetYaku() {}

  private static final ScoringYaku[] YAKU = ScoringYaku.values();

  /** 数牌の 3 色。{@code Group} で宣言した順に並ぶ。 */
  private static final Tiles.Group[] SUITS =
      Arrays.stream(Tiles.Group.values()).filter(Tiles.Group::suited).toArray(Tiles.Group[]::new);

  /** 色ごとに、その色の牌の種類の集合。 */
  private static final long[] SUIT_KINDS =
      Arrays.stream(SUITS).mapToLong(suit -> Tiles.range(suit.first(), suit.last())).toArray();

  /** 一気通貫になる 3 つの順子（123・456・789）の先頭の牌を、色ごとに集合で持つ。 */
  static final long[] STRAIGHTS =
      Arrays.stream(SUITS)
          .mapToLong(
              suit ->
                  Tiles.bit(suit.first())
                      | Tiles.bit(suit.first() + HandShape.MELD_SIZE)
                      | Tiles.bit(suit.first() + 2 * HandShape.MELD_SIZE))
          .toArray();

  /** 数ごとに、3 色の同じ数の牌の種類の集合。三色同順では順子の先頭、三色同刻では刻子の種類になる。 */
  static final long[] SAME_NUMBERS =
      IntStream.range(0, Tiles.SUIT_SIZE)
          .mapToLong(
              number ->
                  Arrays.stream(SUITS)
                      .mapToLong(suit -> Tiles.bit(suit.first() + number))
                      .reduce(0, (a, b) -> a | b))
          .toArray();

  /** 順子の先頭になれる牌（各色の 1〜7）を、3 色まとめて集合で持つ。 */
  static final long RUN_STARTS =
      Arrays.stream(SUITS)
          .mapToLong(suit -> Tiles.range(suit.first(), suit.last() - HandShape.MELD_SIZE + 1))
          .reduce(0, (a, b) -> a | b);

  /** 么九牌を含む順子（123・789）の先頭の牌を、3 色まとめて集合で持つ。 */
  static final long OUTSIDE_RUNS =
      Arrays.stream(SUITS)
          .mapToLong(
              suit -> Tiles.bit(suit.first()) | Tiles.bit(suit.last() - HandShape.MELD_SIZE + 1))
          .reduce(0, (a, b) -> a | b);

  /** 1 色の 9 つの数（0 始まり）に全てビットを立てたマスク。 */
  private static final long NUMBERS = (1L << Tiles.SUIT_SIZE) - 1;

  /**
   * その種類の刻子・槓子に付く役牌の翻を返す。三元牌は 1、自風と場風はそれぞれ 1 で、両方なら 2（連風牌）。どちらでもない風牌（三人打ちの北を
   * 含む）は 0。
   *
   * @param kind 牌の種類
   * @param seatWind 自風の種類
   * @param roundWind 場風の種類
   * @return 翻（0〜2）
   */
  public static int yakuhaiHan(int kind, int seatWind, int roundWind) {
    return han(yakuhai(Tiles.bit(kind), seatWind, roundWind), false);
  }

  /** 刻子・槓子の種類の集合から、役牌の役の集合を返す。連風牌の刻子には、自風の役と場風の役の両方が付く。 */
  static long yakuhai(long triplets, int seatWind, int roundWind) {
    return when(ScoringYaku.YAKUHAI_HAKU, Tiles.contains(triplets, Tiles.HAKU))
        | when(ScoringYaku.YAKUHAI_HATSU, Tiles.contains(triplets, Tiles.HATSU))
        | when(ScoringYaku.YAKUHAI_CHUN, Tiles.contains(triplets, Tiles.CHUN))
        | when(ScoringYaku.YAKUHAI_SEAT, Tiles.contains(triplets, seatWind))
        | when(ScoringYaku.YAKUHAI_ROUND, Tiles.contains(triplets, roundWind));
  }

  /** 役の集合の翻の和（役満は 0）。 */
  static int han(long yaku, boolean closed) {
    int han = 0;
    for (long rest = yaku; rest != 0; rest &= rest - 1) {
      han += YAKU[Long.numberOfTrailingZeros(rest)].han(closed);
    }
    return han;
  }

  /**
   * 同じ数の牌が 3 色とも集合にあるか（三色同順・三色同刻）。各色をその色の 1 が最下位のビットに来るまでずらして重ね、3 色に
   * 共通の数があるかを見る。
   */
  static boolean inEverySuit(long kinds) {
    long numbers = NUMBERS;
    for (Tiles.Group suit : SUITS) {
      numbers &= kinds >>> suit.first();
    }
    return numbers != 0;
  }

  /** 一気通貫の 3 つの順子が、どれかの色でそろっているか。 */
  static boolean straight(long runs) {
    for (long straight : STRAIGHTS) {
      if ((runs & straight) == straight) {
        return true;
      }
    }
    return false;
  }

  /** 刻子が全て么九牌で、順子が全て么九牌を含むか（混全帯么九・純全帯么九の面子の条件）。 */
  static boolean outside(long triplets, long runs) {
    return (triplets & ~Tiles.TERMINALS_AND_HONORS) == 0 && (runs & ~OUTSIDE_RUNS) == 0;
  }

  /** 種類の集合にある数牌の色の数。 */
  static int suitCount(long kinds) {
    int suits = 0;
    for (long suit : SUIT_KINDS) {
      if ((kinds & suit) != 0) {
        suits++;
      }
    }
    return suits;
  }

  static long when(ScoringYaku yaku, boolean holds) {
    return holds ? yaku.bit() : 0;
  }
}
