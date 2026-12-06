package com.epsilon.mahjong.score;

import com.epsilon.mahjong.rules.RuleFlag;
import com.epsilon.mahjong.rules.VariantScoped;
import com.epsilon.mahjong.tile.Tiles;

/**
 * 公開した面子（副露と暗槓）から見て、和了の形でまだ作れる役。和了の形は 4 面子と 1 雀頭で、同じ種類は公開した面子と合わせて 4 枚まで、
 * ルールにある種類だけを使う。公開した面子が無ければ、どの役も作れる。判定は和了の採点と同じ部品（{@link SetYaku}）を使う。
 */
public enum MeldYaku implements VariantScoped {
  /** 断么九。公開した面子に么九牌が無い。 */
  TANYAO(null, ScoringYaku.TANYAO) {
    @Override
    boolean possible(MeldSets sets) {
      return (sets.kinds() & Tiles.TERMINALS_AND_HONORS) == 0;
    }
  },
  /** 混一色・清一色。公開した面子の数牌が 1 色以下。 */
  FLUSH(null, ScoringYaku.HONITSU, ScoringYaku.CHINITSU) {
    @Override
    boolean possible(MeldSets sets) {
      return SetYaku.suitCount(sets.kinds()) <= 1;
    }
  },
  /** 対々和。公開した面子にチーが無い。チーの無いルールでは、いつも作れるので語彙に入れない。 */
  TOITOI(RuleFlag.CHI, ScoringYaku.TOITOI) {
    @Override
    boolean possible(MeldSets sets) {
      return sets.runs() == 0;
    }
  },
  /** 混全帯么九・純全帯么九。公開した面子が全て么九牌を含み、么九牌を含む順子が公開した面子にあるか、残りの面子で作れる。 */
  OUTSIDE(null, ScoringYaku.CHANTA, ScoringYaku.JUNCHAN) {
    @Override
    boolean possible(MeldSets sets) {
      if (!SetYaku.outside(sets.triplets(), sets.runs())) {
        return false;
      }
      if (sets.runs() != 0) {
        return true;
      }
      for (long rest = SetYaku.OUTSIDE_RUNS; rest != 0; rest &= rest - 1) {
        if (sets.completes(Long.lowestOneBit(rest), true)) {
          return true;
        }
      }
      return false;
    }
  },
  /** 一気通貫。どれかの色の 123・456・789 を、公開した面子と残りの面子でそろえられる。 */
  STRAIGHT(null, ScoringYaku.ITTSU) {
    @Override
    boolean possible(MeldSets sets) {
      return completesAny(sets, SetYaku.STRAIGHTS, true);
    }
  },
  /** 三色同順・三色同刻。どれかの数の 3 色の順子か刻子を、公開した面子と残りの面子でそろえられる。 */
  THREE_COLOR(null, ScoringYaku.SANSHOKU, ScoringYaku.SANSHOKU_DOUKOU) {
    @Override
    boolean possible(MeldSets sets) {
      return completesAny(sets, SetYaku.SAME_NUMBERS, true)
          || completesAny(sets, SetYaku.SAME_NUMBERS, false);
    }
  };

  static final MeldYaku[] VALUES = values();

  private final RuleFlag requires;
  private final long yaku;

  MeldYaku(RuleFlag requires, ScoringYaku... yaku) {
    this.requires = requires;
    long bits = 0;
    for (ScoringYaku one : yaku) {
      bits |= one.bit();
    }
    this.yaku = bits;
  }

  /** この役に当たる和了の役の集合（{@link ScoringYaku#bit} の和）。 */
  public long yaku() {
    return yaku;
  }

  @Override
  public RuleFlag requires() {
    return requires;
  }

  /** 公開した面子から見て、まだ作れるなら true。 */
  abstract boolean possible(MeldSets sets);

  private static boolean completesAny(MeldSets sets, long[] groups, boolean run) {
    for (long group : groups) {
      if (sets.completes(group, run)) {
        return true;
      }
    }
    return false;
  }
}
