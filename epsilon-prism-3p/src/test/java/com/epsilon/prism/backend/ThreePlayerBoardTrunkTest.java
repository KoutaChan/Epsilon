package com.epsilon.prism.backend;

import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.model.PrismShape;
import org.testng.annotations.Test;

public class ThreePlayerBoardTrunkTest {
  // 固定局面・種 76 で測った、HIP の CPU の FP32 に対する相対 RMS。
  private static final double BASELINE_RELATIVE_RMS = 0.0164051724;

  @Test(groups = "gpu")
  public void fullHistoryScoresMatchCpu() {
    BoardTrunkScores.verify(Variant.TENHOU_3P, new PrismShape.V4(), BASELINE_RELATIVE_RMS);
  }

  @Test(groups = "gpu")
  public void batchingKeepsRowsBitwise() {
    BoardTrunkScores.verifyBatching(Variant.TENHOU_3P, new PrismShape.V4());
  }
}
