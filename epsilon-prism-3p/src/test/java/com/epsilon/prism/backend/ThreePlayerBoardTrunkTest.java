package com.epsilon.prism.backend;

import com.epsilon.mahjong.rules.Variant;
import org.testng.annotations.Test;

public class ThreePlayerBoardTrunkTest {
  // 固定局面・種 76 で測った、CPU の FP32 に対する相対 RMS。HIP（0.0156947075）と CUDA の sm_86（0.0155323761）の大きい方。
  private static final double BASELINE_RELATIVE_RMS = 0.0156947075;

  @Test(groups = "rocm")
  public void fullHistoryScoresMatchCpu() {
    BoardTrunkScores.verify(Variant.TENHOU_3P, BASELINE_RELATIVE_RMS);
  }

  @Test(groups = "rocm")
  public void batchingKeepsRowsBitwise() {
    BoardTrunkScores.verifyBatching(Variant.TENHOU_3P);
  }
}
