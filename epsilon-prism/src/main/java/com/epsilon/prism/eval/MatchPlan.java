package com.epsilon.prism.eval;

import com.epsilon.agent.eval.ArenaPlan;
import com.epsilon.agent.eval.Seating;
import com.epsilon.agent.eval.Split;
import com.epsilon.agent.eval.WallSet;
import com.epsilon.agent.policy.Policy;
import com.epsilon.mahjong.engine.DrawOrder;
import com.epsilon.mahjong.rules.RankUtility;
import com.epsilon.mahjong.rules.Variant;
import java.util.List;

/**
 * 対戦の条件。種と番号が同じ牌山は、打ち手を替えても同じ牌山になる。
 *
 * @param split 候補と相手の席の数
 * @param seed 牌山の種
 * @param firstWall 最初の牌山の番号
 * @param walls 牌山の数（2 以上）
 * @param points 1 位から順に並べた、順位の点。空なら順位だけを比べる
 */
public record MatchPlan(
    Variant variant, Split split, long seed, long firstWall, int walls, List<Double> points) {

  public MatchPlan {
    points = List.copyOf(points);
    if (split.slots() != 2 || split.seatCount() != variant.seats()) {
      throw new IllegalArgumentException(
          "Split " + split + " does not fill a " + variant + " table");
    }
    if (firstWall < 0 || walls < 2) {
      throw new IllegalArgumentException(
          "A match needs at least two walls from a non-negative number: "
              + firstWall
              + "+"
              + walls);
    }
    if (!points.isEmpty() && points.size() != variant.seats()) {
      throw new IllegalArgumentException(
          "Expected points for " + variant.seats() + " places, found " + points.size());
    }
  }

  /** 順位の点を決めてあるか。 */
  public boolean scored() {
    return !points.isEmpty();
  }

  /** 牌山 1 つで打つ半荘の数。 */
  public int gamesPerWall() {
    return split.placements();
  }

  /** 牌山の一部を打つ卓の計画。 */
  ArenaPlan arena(Policy candidate, Policy opponent, int from, int count) {
    return new ArenaPlan(
        variant,
        List.of(candidate, opponent),
        Seating.EVERY_PLACEMENT,
        List.of(split),
        DrawOrder.SEAT_STREAMS,
        WallSet.FIXED,
        seed,
        firstWall + from,
        count,
        RankUtility.AVERAGE_RANK);
  }
}
