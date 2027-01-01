package com.epsilon.prism.core;

import com.epsilon.agent.facts.TileCounts;
import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationSchema.EventKind;
import com.epsilon.mahjong.engine.WinSettlementProjection.SettlementAssumption;
import com.epsilon.mahjong.rules.DealerOutcome;
import com.epsilon.mahjong.rules.Placement;
import com.epsilon.mahjong.rules.Progression;
import com.epsilon.mahjong.rules.RoundOutcome;
import com.epsilon.mahjong.rules.ScoreMath;
import com.epsilon.mahjong.rules.Settlement;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.TileSet;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.prism.input.WinFacts;
import java.util.Arrays;

/**
 * 和了すると半荘が終わる判断で、和了とほかの手のどちらが良いかを、公開の情報だけから決める。
 *
 * <p>裏ドラが何枚乗っても 1 位で終わる和了より良い手は無い。何枚乗っても最下位で終わるツモより悪い手も無い。ロンでは、同じ打牌をほかの席も
 * ロンすると放銃した席が自分より下になりうるので、最下位で終わる方は決めない。1 位で終わる方は、自分だけがロンしたときの点で決める。
 *
 * <p>作業領域を使い回すので、同時に使えるのは 1 つのスレッドだけ。
 */
public final class AgariOrder {

  /** 和了を、ほかの手と比べた結果。 */
  public enum Verdict {
    /** どちらが良いとも決まらない。 */
    OPEN,
    /** 和了がどの手よりも良い。 */
    BEST,
    /** 和了がどの手よりも悪い。 */
    WORST
  }

  /**
   * 1 つの判断での、和了とほかの手の順序。
   *
   * @param verdict 和了を、ほかの手と比べた結果
   * @param win 和了の手の番号。{@link Verdict#OPEN} なら −1
   */
  public record Order(Verdict verdict, int win) {

    private static final Order OPEN = new Order(Verdict.OPEN, -1);

    /** 選んでよい手なら true。和了がどの手よりも良ければ和了だけ、どの手よりも悪ければ和了のほかの手だけを選べる。 */
    public boolean allows(int action) {
      return switch (verdict) {
        case OPEN -> true;
        case BEST -> action == win;
        case WORST -> action != win;
      };
    }

    /**
     * 手ごとの価値を順序に合わせる。変えるのは和了の価値だけで、合っていなければ、ほかのどの手よりも大きい（または小さい）値のうち、最も近い値に
     * する。
     *
     * @param values 手ごとの価値。どれも有限であること
     */
    public void clamp(float[] values) {
      float most = Float.NEGATIVE_INFINITY, least = Float.POSITIVE_INFINITY;
      for (int action = 0; action < values.length; action++) {
        if (action == win) continue;
        most = Math.max(most, values[action]);
        least = Math.min(least, values[action]);
      }
      switch (verdict) {
        case OPEN -> {}
        case BEST ->
            values[win] = Math.max(values[win], Math.min(Math.nextUp(most), Float.MAX_VALUE));
        case WORST ->
            values[win] = Math.min(values[win], Math.max(Math.nextDown(least), -Float.MAX_VALUE));
      }
    }
  }

  private final Variant variant;
  private final TileCounts tiles;

  /** 和了の後の点。絶対席の順。 */
  private final int[] points;

  /** 和了した手にある、種類ごとの枚数。面子・抜いた北・和了牌を含む。 */
  private final int[] owned = new int[Tiles.KINDS];

  public AgariOrder(Variant variant) {
    this.variant = variant;
    tiles = new TileCounts(variant);
    points = new int[variant.seats()];
  }

  /**
   * 判断の順序を求める。
   *
   * @throws IllegalArgumentException 判断の記録のルールが、作ったときと違うとき
   */
  public Order of(Observation o) {
    if (o.variant() != variant) {
      throw new IllegalArgumentException(
          "Variant mismatch: expected " + variant + " but found " + o.variant());
    }
    if (o.wins() == 0) return Order.OPEN;
    Verdict verdict = verdict(o);
    if (verdict == Verdict.OPEN) return Order.OPEN;
    int win = 0;
    while (o.winOf(win) < 0) win++;
    return new Order(verdict, win);
  }

  private Verdict verdict(Observation o) {
    int indicators = o.winUraIndicators(0);
    if (!o.winUraEligible(0) || o.winYakuman(0) > 0 || indicators == 0) {
      return verdict(o, WinFacts.settlesGame(o, 0, points));
    }
    int han = o.winHan(0), fu = o.winFu(0);
    Verdict verdict = null;
    for (int counts = uraCounts(o, indicators); counts != 0; counts &= counts - 1) {
      int ura = Integer.numberOfTrailingZeros(counts);
      Verdict next = verdict(o, settle(o, ScoreMath.base(han + ura, fu, 0)));
      if (next == Verdict.OPEN || verdict != null && next != verdict) return Verdict.OPEN;
      verdict = next;
    }
    return verdict;
  }

  /** {@link #points} の点で半荘が終わるかどうかと、その点での自分の順位から決める。 */
  private Verdict verdict(Observation o, boolean finishes) {
    if (!finishes) return Verdict.OPEN;
    int rank = Placement.rank(points, o.observer());
    if (rank == 0) return Verdict.BEST;
    return tsumo(o) && rank == variant.seats() - 1 ? Verdict.WORST : Verdict.OPEN;
  }

  private static boolean tsumo(Observation o) {
    return o.winSettlement(0) == SettlementAssumption.EXACT_TSUMO;
  }

  /** 基本点が base の和了を精算した点を {@link #points} に書き、半荘が終わるなら true を返す。ロンは単独の和了とみなす。 */
  private boolean settle(Observation o, int base) {
    int winner = o.observer(), dealer = o.absoluteSeat(o.dealer());
    Arrays.fill(points, 0);
    if (tsumo(o)) {
      Settlement.tsumo(variant, base, winner, dealer, o.honba(), RoundOutcome.NO_SEAT, points);
    } else {
      int loser = o.absoluteSeat(o.lastEventSeat());
      Settlement.ron(variant, base, winner, loser, dealer, o.honba(), RoundOutcome.NO_SEAT, points);
    }
    points[winner] += o.kyotaku() * Variant.DEPOSIT;
    for (int seat = 0; seat < points.length; seat++) {
      points[o.absoluteSeat(seat)] += o.score(seat);
    }
    return Progression.finishes(
        variant,
        o.kyoku(),
        points,
        winner == dealer ? DealerOutcome.CONTINUES : DealerOutcome.PASSES);
  }

  /** 立直の和了に乗りうる裏ドラの枚数の集合。下から k 番目（0 始まり）のビットが k 枚。 */
  private int uraCounts(Observation o, int indicators) {
    tiles.load(o);
    collectOwned(o);
    TileSet set = variant.tiles();
    int[] unseen = new int[Tiles.COPIES + 1]; // [表示牌 1 枚で乗る枚数] → 見えない牌の枚数
    for (long rest = set.kinds(); rest != 0; rest &= rest - 1) {
      int kind = Long.numberOfTrailingZeros(rest);
      unseen[owned[set.doraOf(kind)]] += tiles.unseen(kind);
    }
    int[] counts = new int[indicators + 1]; // [めくった枚数] → 乗りうる枚数の集合
    counts[0] = 1;
    for (int ura = 0; ura < unseen.length; ura++) {
      // 多い方から書くので、足す元はどれも、この種類をまだ数えていない。
      for (int drawn = indicators; drawn > 0; drawn--) {
        for (int n = 1; n <= Math.min(drawn, unseen[ura]); n++) {
          counts[drawn] |= counts[drawn - n] << n * ura;
        }
      }
    }
    return counts[indicators];
  }

  /** 立直した手なので、面子は暗槓だけ。 */
  private void collectOwned(Observation o) {
    o.handCounts(owned);
    owned[Tiles.PEI] += o.nuki(0);
    for (int event = 0; event < o.events(); event++) {
      if (o.eventKind(event) == EventKind.MELD && o.eventAuthor(event) == 0) {
        owned[o.meld(event).base()] += Tiles.COPIES;
      }
    }
    if (!tsumo(o)) owned[o.lastEventTile()]++;
  }
}
