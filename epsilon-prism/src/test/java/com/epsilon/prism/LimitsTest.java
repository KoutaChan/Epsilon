package com.epsilon.prism;

import static org.testng.Assert.assertEquals;

import com.epsilon.mahjong.rules.RuleFlag;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Tiles;
import org.testng.annotations.Test;

public class LimitsTest {

  @Test
  public void depositsCanConsumeAllStartingPoints() {
    for (Variant variant : Variant.values()) {
      assertEquals(
          Limits.maxKyotaku(variant) * Variant.DEPOSIT, variant.seats() * variant.startPoints());
    }
  }

  @Test
  public void theDoraLimitIncludesRedFivesAndExtractedNorths() {
    for (Variant variant : Variant.values()) {
      int reds = 0;
      for (int i = 0; i < variant.tiles().size(); i++) {
        if (variant.tiles().red(variant.tiles().physicalId(i))) reds++;
      }
      int norths = variant.has(RuleFlag.NUKI) ? Tiles.COPIES : 0;
      assertEquals(Limits.akaTiles(variant), reds);
      assertEquals(Limits.maxDora(variant), Limits.MAX_INDICATORS * Tiles.COPIES + reds + norths);
    }
  }
}
