package com.epsilon.mahjong.rules;

import java.util.Arrays;
import java.util.List;
import org.testng.Assert;
import org.testng.annotations.Test;

/** 報酬として書ける値と、model.json と解析結果に入る単位の名前を確かめる。 */
public class RankRewardTest {

  @Test
  public void unitsKeepTheirNames() {
    Assert.assertEquals(
        Arrays.stream(RewardUnit.values()).map(Enum::name).toList(),
        List.of("TENHOU_PT", "RANK", "POINTS"));
  }

  @Test
  public void acceptsRewardsThatFallWithTheRankWithinTheScale() {
    RankReward reward = new RankReward(RewardUnit.TENHOU_PT, 135, List.of(90.0, 45.0, 0.0, -135.0));
    Assert.assertEquals(reward.ranks(), List.of(90.0, 45.0, 0.0, -135.0));
    reward.requireSeats(Variant.TENHOU_4P);
    new RankReward(RewardUnit.RANK, 1, List.of(1.0, 1.0, -1.0));
    Assert.assertEquals(
        new RankReward(RewardUnit.RANK, 1, List.of(1.0, -0.0, -1.0)),
        new RankReward(RewardUnit.RANK, 1, List.of(1.0, 0.0, -1.0)));
  }

  @Test
  public void rejectsRewardsThatBreakTheContract() {
    List<Double> ranks = List.of(90.0, 45.0, 0.0, -135.0);
    assertRejected(null, 135, ranks);
    assertRejected(RewardUnit.TENHOU_PT, 0, ranks);
    assertRejected(RewardUnit.TENHOU_PT, -135, ranks);
    assertRejected(RewardUnit.TENHOU_PT, Double.NaN, ranks);
    assertRejected(RewardUnit.TENHOU_PT, Double.POSITIVE_INFINITY, ranks);
    assertRejected(RewardUnit.TENHOU_PT, 135, null);
    assertRejected(RewardUnit.TENHOU_PT, 135, List.of());
    assertRejected(RewardUnit.TENHOU_PT, 135, Arrays.asList(90.0, null, 0.0, -135.0));
    assertRejected(RewardUnit.TENHOU_PT, 135, List.of(90.0, Double.NaN, 0.0, -135.0));
    assertRejected(RewardUnit.TENHOU_PT, 135, List.of(45.0, 90.0, 0.0, -135.0));
    assertRejected(RewardUnit.TENHOU_PT, 90, ranks);
  }

  @Test
  public void rejectsAnotherNumberOfSeats() {
    RankReward reward = new RankReward(RewardUnit.TENHOU_PT, 135, List.of(90.0, 45.0, 0.0, -135.0));
    Assert.assertThrows(
        IllegalArgumentException.class, () -> reward.requireSeats(Variant.TENHOU_3P));
  }

  private static void assertRejected(RewardUnit unit, double scale, List<Double> ranks) {
    Assert.assertThrows(IllegalArgumentException.class, () -> new RankReward(unit, scale, ranks));
  }
}
