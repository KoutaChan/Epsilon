package com.epsilon.mahjong.rules;

import java.util.List;
import java.util.Objects;

/**
 * 最終順位の報酬を、表示する単位で書いたもの。順位 r の報酬は効用 u_r（{@link RankUtility}）の scale 倍。効用の単位の値（手の価値と、
 * その差）に scale を掛けると、この単位の値になる。
 *
 * @param unit 単位
 * @param scale 効用 1 がこの単位でいくつか（正の有限の値）
 * @param ranks 順位ごとの報酬（1 位から、席の数だけ並ぶ）。下の順位ほど小さいか同じで、絶対値は scale を超えない。負の 0 は 0 にして持つ
 */
public record RankReward(RewardUnit unit, double scale, List<Double> ranks) {

  /** 報酬の絶対値が scale を超えてよい割合（丸めの分）。 */
  private static final double TOLERANCE = 1e-9;

  /**
   * 報酬を確かめる。
   *
   * @throws IllegalArgumentException 単位が無いとき、scale が正の有限の値でないとき、報酬が無いか有限でないとき、下の順位の報酬が上の
   *     順位より大きいとき、または報酬の絶対値が scale を超えるとき
   */
  public RankReward {
    if (unit == null) {
      throw new IllegalArgumentException(
          "reward unit must be one of " + List.of(RewardUnit.values()));
    }
    if (!(scale > 0) || !Double.isFinite(scale)) {
      throw new IllegalArgumentException("reward scale must be positive and finite: " + scale);
    }
    if (ranks == null || ranks.isEmpty() || ranks.stream().anyMatch(Objects::isNull)) {
      throw new IllegalArgumentException("reward ranks must list one number per rank: " + ranks);
    }
    ranks = ranks.stream().map(reward -> reward + 0.0).toList();
    for (int rank = 0; rank < ranks.size(); rank++) {
      double reward = ranks.get(rank);
      if (!(Math.abs(reward) <= scale * (1 + TOLERANCE))) {
        throw new IllegalArgumentException(
            "reward ranks must lie within the scale " + scale + ": " + ranks);
      }
      if (rank > 0 && reward > ranks.get(rank - 1)) {
        throw new IllegalArgumentException("reward ranks must not increase: " + ranks);
      }
    }
  }

  /** 1 位から並べた順位の効用。 */
  public double[] utilities() {
    return ranks.stream().mapToDouble(reward -> reward / scale).toArray();
  }

  /**
   * 報酬の数がルールの席の数と同じことを確かめる。
   *
   * @throws IllegalArgumentException 数が違うとき
   */
  public void requireSeats(Variant variant) {
    if (ranks.size() != variant.seats()) {
      throw new IllegalArgumentException(
          "reward lists " + ranks.size() + " ranks, " + variant + " has " + variant.seats());
    }
  }
}
