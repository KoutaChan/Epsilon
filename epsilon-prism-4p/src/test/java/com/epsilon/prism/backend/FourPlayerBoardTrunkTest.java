package com.epsilon.prism.backend;

import com.epsilon.mahjong.rules.Variant;
import org.testng.annotations.Test;

public class FourPlayerBoardTrunkTest {
  // 580ee2bda の V4_S と同じ固定局面・種76で測った、CPU BF16 に対する相対 RMS。
  private static final double BASELINE_RELATIVE_RMS = 0.0033076544;

  @Test(groups = "rocm")
  public void fullHistoryScoresMatchCpu() {
    BoardTrunkScores.verify(Variant.TENHOU_4P, BASELINE_RELATIVE_RMS);
  }

  @Test(groups = "rocm")
  public void batchingKeepsRowsBitwise() {
    BoardTrunkScores.verifyBatching(Variant.TENHOU_4P);
  }
}
