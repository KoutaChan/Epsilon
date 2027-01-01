package com.epsilon.prism.train;

import com.epsilon.agent.settings.Key;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.mahjong.rules.RewardUnit;
import java.util.List;
import java.util.stream.IntStream;

/**
 * 最終順位の配点。
 *
 * <p>学習に使う効用は、配点から平均を引き、1 位と最下位の差を 5/3 にそろえた値。温度や損失の係数が、どの配点でも同じ大きさで効く。1 つの順位だけが平均から遠く離れた配点では、
 * その順位の絶対値が 1 を超えない所まで差を縮める。
 */
public record RewardSettings(
    @Key(doc = "配点の単位。TENHOU_PT は天鳳の段位 pt、RANK は順位（隣との差が 1 の配点だけ）、POINTS はそのほかの順位点", value = "RANK")
        RewardUnit unit,
    @Key(doc = "1 位から並べた配点。平均を引いてから使うので、差だけが意味を持つ", value = "[1.5, 0.5, -0.5, -1.5]")
        List<Double> points) {

  /** 1 位と最下位の効用の差。 */
  private static final double SPAN = 5. / 3;

  public RewardSettings {
    if (points.size() < 2 || !(points.getFirst() > points.getLast())) {
      throw new IllegalArgumentException("points must fall from the first to the last rank");
    }
    if (unit == RewardUnit.RANK && !fallsByOne(points)) {
      throw new IllegalArgumentException(
          "points in RANK must fall by 1 per rank; set unit = POINTS for other points: " + points);
    }
    reward(unit, points);
  }

  /** 隣の順位との差が全て 1 か。 */
  private static boolean fallsByOne(List<Double> points) {
    return IntStream.range(1, points.size())
        .allMatch(rank -> Math.abs(points.get(rank - 1) - points.get(rank) - 1) < 1e-9);
  }

  /** 平均を引いて幅をそろえた配点。モデルのファイルに書き、効用もここから決める。 */
  public RankReward reward() {
    return reward(unit, points);
  }

  private static RankReward reward(RewardUnit unit, List<Double> points) {
    double mean = points.stream().mapToDouble(Double::doubleValue).average().orElseThrow();
    List<Double> centered = points.stream().map(point -> point - mean).toList();
    double largest = centered.stream().mapToDouble(Math::abs).max().orElseThrow();
    double scale = Math.max((points.getFirst() - points.getLast()) / SPAN, largest);
    return new RankReward(unit, scale, centered);
  }
}
