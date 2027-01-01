package com.epsilon.mahjong.score;

import com.epsilon.mahjong.action.Meld;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Tiles;

/**
 * 1 席の公開した面子（副露と暗槓）を、牌の種類・順子・刻子・槓子の集合にまとめる。そこからまだ作れる役（{@link MeldYaku}）と、面子に付く
 * 役牌の翻を返す。面子を入れ直して使い回し、そのときメモリを確保しない。
 */
public final class MeldSets {

  /** ルールにある牌の種類。 */
  private final long ruleKinds;

  private int count;
  private long kinds;
  private long runs;
  private long triplets;
  private long kans;

  /**
   * 面子の無い状態で作る。
   *
   * @param variant ルール（使う牌の種類を決める）
   */
  public MeldSets(Variant variant) {
    ruleKinds = variant.tiles().kinds();
  }

  /** 面子を空にする。 */
  public void clear() {
    count = 0;
    kinds = 0;
    runs = 0;
    triplets = 0;
    kans = 0;
  }

  /**
   * 面子を足す。
   *
   * @param meld 副露か暗槓
   * @throws IllegalStateException 面子が {@link Variant#MAX_MELDS} を超えるとき
   */
  public void add(Meld meld) {
    if (count == Variant.MAX_MELDS) {
      throw new IllegalStateException("A seat has at most " + Variant.MAX_MELDS + " melds");
    }
    count++;
    kinds |= meld.kinds();
    long base = Tiles.bit(meld.base());
    if (meld.type() == Meld.Type.CHI) {
      runs |= base;
    } else {
      triplets |= base;
      kans |= meld.type().kan() ? base : 0;
    }
  }

  /** 面子の数。 */
  public int count() {
    return count;
  }

  /** 面子にある牌の種類の集合。 */
  public long kinds() {
    return kinds;
  }

  /** チーの順子の先頭の牌の種類の集合。 */
  long runs() {
    return runs;
  }

  /** ポン・槓の牌の種類の集合。 */
  long triplets() {
    return triplets;
  }

  /**
   * 面子の刻子・槓子に付く役牌の翻の和を返す。
   *
   * @param seatWind 自風の種類
   * @param roundWind 場風の種類
   * @return 翻
   */
  public int yakuhaiHan(int seatWind, int roundWind) {
    return SetYaku.han(SetYaku.yakuhai(triplets, seatWind, roundWind), false);
  }

  /**
   * 役がまだ作れるかを返す。
   *
   * @param yaku 役
   * @return まだ作れるなら true
   */
  public boolean possible(MeldYaku yaku) {
    return yaku.possible(this);
  }

  /** まだ作れる役の集合（k 番目のビットが ordinal k の役）を返す。 */
  public long possible() {
    long possible = 0;
    for (MeldYaku yaku : MeldYaku.VALUES) {
      if (yaku.possible(this)) {
        possible |= 1L << yaku.ordinal();
      }
    }
    return possible;
  }

  /**
   * 型の 3 面子を、公開した面子と残りの面子で全てそろえられるかを返す。足りない面子の数が残りの面子の数以下で、足りない面子の牌の種類がルールに
   * あり、足りない順子の牌が槓で尽きていないこと。公開した面子のうち型に入らないものは 1 つ以下になるので、ほかに牌が尽きることは無い。
   *
   * @param group 型の面子（順子なら先頭の牌の種類の集合、刻子なら牌の種類の集合）
   * @param run 型の面子が順子なら true
   * @return そろえられるなら true
   */
  boolean completes(long group, boolean run) {
    if (run && (group & ~SetYaku.RUN_STARTS) != 0) {
      return false;
    }
    long missing = group & ~(run ? runs : triplets);
    long needed = run ? missing | missing << 1 | missing << 2 : missing;
    return Long.bitCount(missing) <= Variant.MAX_MELDS - count
        && (needed & ~ruleKinds) == 0
        && !(run && (needed & kans) != 0);
  }
}
