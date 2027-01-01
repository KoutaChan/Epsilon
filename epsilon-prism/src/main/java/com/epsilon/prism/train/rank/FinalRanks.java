package com.epsilon.prism.train.rank;

import com.epsilon.mahjong.rules.TableState;

/** 精算を終えた局末の状態から、最終順位の確率を見込む。どのスレッドからも呼べ、同じ状態には同じ値を返す。 */
@FunctionalInterface
public interface FinalRanks {

  /**
   * 確率 [絶対席][順位] を並べた新しい列。
   *
   * @param next 半荘が続く時の、次の局の始めの状態
   */
  double[] ranks(TableState next);

  /** 今の点の順位を、そのまま最終順位とみなした確率。半荘が終わった状態なら、実際の順位になる。 */
  static double[] standing(TableState table) {
    int seats = table.variant().seats();
    var ranks = new double[seats * seats];
    for (int seat = 0; seat < seats; seat++) ranks[seat * seats + table.rank(seat)] = 1;
    return ranks;
  }
}
