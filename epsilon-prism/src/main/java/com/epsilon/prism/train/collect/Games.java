package com.epsilon.prism.train.collect;

import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.Decisions;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.util.SeedMixer;

/** 同じ牌山・席・手順で抽選をそろえる。 */
final class Games {
  // 方策の抽選に使う再現用の種。牌山を作る Engine の乱数列とは分け、山の番号は座標として使う。
  static final long POLICY_SEED = 0x1d7b5f9032e6a84cL;
  // 分岐の判定と行動の抽選にも別の乱数を割り当てる。
  private static final long SPLIT = 0x53504c4954L;
  private static final long DRAW = 0x44524157L;

  private Games() {}

  // バッチの組み方や枝によらず、同じ山・席・判断の番号から同じ抽選値を得る。
  static double coin(long wall, int seat, long id, boolean branch) {
    return (SeedMixer.derive(POLICY_SEED, branch ? SPLIT : DRAW, wall, seat, id) >>> 11)
        * 0x1.0p-53;
  }

  /** 判断 j の席の手順と、応答なら相手の席と牌、その手順で同じ牌が出た回数を表す値。 */
  static long stage(Engine engine, int j) {
    var d = engine.decisions();
    int s = d.seat(j);
    int offer = 0;
    var view = engine.view(s);
    var events = view.events();
    int seats = view.variant().seats();
    int discards = events.riverSize(s);
    for (int i = 0; i < d.legalCount(j); i++)
      if (Action.of(d.legal(j, i)).type() == Action.Type.PASS) {
        var last = view.last();
        offer = 1 + seats * last.tile() + Math.floorMod(last.seat() - s, seats);
        // 鳴きで自分の手番が飛ぶと、同じ相手の同じ牌にもう一度応じることがある。
        for (int k = events.riverSize(last.seat()) - 2; k >= 0; k--) {
          int e = events.river(last.seat(), k);
          if (discards > 0 && e < events.river(s, discards - 1)) break;
          if (events.tile(e) == last.tile()) offer += 1 << 8;
        }
      }
    return (long) offer << 16 | discards << 8 | events.calls(s);
  }

  /** 判断 j の、行動の番号が move の合法手の番号。無ければ -1。 */
  static int index(Decisions d, int j, int move) {
    for (int i = 0; i < d.legalCount(j); i++) if (d.legal(j, i) == move) return i;
    return -1;
  }

  /**
   * p の確率で1手を抽選する。乱数は key と手そのものから決まる。合法手の並びや他の手の価値が少し違っても、同じ手には同じ乱数が当たるので、
   * 分かれた続きの間で偶然の食い違いが減る。
   */
  static int draw(double[] p, Decisions d, int j, long key) {
    int best = -1;
    double high = Double.NEGATIVE_INFINITY;
    for (int i = 0; i < p.length; i++) {
      if (p[i] == 0) continue;
      double noise = uniform(SeedMixer.indexed(key, 0, d.legal(j, i))) + 0x1p-54;
      double x = Math.log(p[i]) - Math.log(-Math.log(noise));
      if (x > high) {
        high = x;
        best = i;
      }
    }
    return best;
  }

  static double uniform(long key) {
    return (key >>> 11) * 0x1p-53;
  }
}
