package com.epsilon.mahjong.rules;

import org.testng.Assert;
import org.testng.annotations.Test;

/** 順位の効用の値と、フィンガープリントや config.json に書く名前を確かめる。 */
public class RankUtilityTest {

  @Test
  public void tenhouKeepsItsNameAndFourPlayerValues() {
    Assert.assertEquals(RankUtility.TENHOU.name(), "TENHOU");
    Assert.assertSame(RankUtility.valueOf("TENHOU"), RankUtility.TENHOU);
    assertValues(RankUtility.TENHOU, Variant.TENHOU_4P, 2.0 / 3, 1.0 / 3, 0, -1);
    assertValues(RankUtility.TENHOU, Variant.TENHOU_3P, 1, 0, -1);
  }

  @Test
  public void averageRankIsLinearInTheRank() {
    for (Variant variant : Variant.values()) {
      int seats = variant.seats();
      for (int rank = 0; rank < seats; rank++) {
        double expected = 1 - 2.0 * rank / (seats - 1);
        Assert.assertEquals(RankUtility.AVERAGE_RANK.value(variant, rank), expected, 1e-15);
      }
    }
    assertValues(RankUtility.AVERAGE_RANK, Variant.TENHOU_4P, 1, 1.0 / 3, -1.0 / 3, -1);
  }

  @Test
  public void everyUtilityFallsWithTheRankInEveryVariant() {
    for (RankUtility utility : RankUtility.values()) {
      for (Variant variant : Variant.values()) {
        for (int rank = 1; rank < variant.seats(); rank++) {
          Assert.assertTrue(
              utility.value(variant, rank) < utility.value(variant, rank - 1),
              utility + " " + variant + " " + rank);
        }
        int outside = variant.seats();
        Assert.assertThrows(
            ArrayIndexOutOfBoundsException.class, () -> utility.value(variant, outside));
      }
    }
  }

  @Test
  public void rewardsAreWrittenInTheUnitOfEachUtility() {
    assertReward(RankUtility.TENHOU, Variant.TENHOU_4P, RewardUnit.TENHOU_PT, 135, 90, 45, 0, -135);
    assertReward(RankUtility.TENHOU, Variant.TENHOU_3P, RewardUnit.TENHOU_PT, 135, 135, 0, -135);
    assertReward(
        RankUtility.AVERAGE_RANK, Variant.TENHOU_4P, RewardUnit.RANK, 1.5, 1.5, 0.5, -0.5, -1.5);
    assertReward(RankUtility.AVERAGE_RANK, Variant.TENHOU_3P, RewardUnit.RANK, 1, 1, 0, -1);
    assertReward(
        RankUtility.AVERAGE_RANK_TENHOU_SPAN,
        Variant.TENHOU_4P,
        RewardUnit.RANK,
        1.8,
        1.5,
        0.5,
        -0.5,
        -1.5);
    assertReward(
        RankUtility.AVERAGE_RANK_TENHOU_SPAN, Variant.TENHOU_3P, RewardUnit.RANK, 1, 1, 0, -1);
  }

  @Test
  public void everyRewardIsTheUtilityTimesItsScale() {
    for (RankUtility utility : RankUtility.values()) {
      for (Variant variant : Variant.values()) {
        RankReward reward = utility.reward(variant);
        reward.requireSeats(variant);
        for (int rank = 0; rank < variant.seats(); rank++) {
          Assert.assertEquals(
              reward.ranks().get(rank),
              reward.scale() * utility.value(variant, rank),
              1e-9,
              utility + " " + variant + " " + rank);
        }
      }
    }
  }

  private static void assertReward(
      RankUtility utility, Variant variant, RewardUnit unit, double scale, double... ranks) {
    RankReward reward = utility.reward(variant);
    Assert.assertEquals(reward.unit(), unit, utility + " " + variant);
    Assert.assertEquals(reward.scale(), scale, 0.0, utility + " " + variant);
    Assert.assertEquals(reward.ranks().size(), ranks.length, utility + " " + variant);
    for (int rank = 0; rank < ranks.length; rank++) {
      Assert.assertEquals(
          Double.doubleToLongBits(reward.ranks().get(rank)),
          Double.doubleToLongBits(ranks[rank]),
          utility + " " + variant + " " + rank);
    }
  }

  private static void assertValues(RankUtility utility, Variant variant, double... expected) {
    for (int rank = 0; rank < expected.length; rank++) {
      Assert.assertEquals(
          utility.value(variant, rank), expected[rank], 0.0, utility + " " + variant + " " + rank);
    }
  }
}
