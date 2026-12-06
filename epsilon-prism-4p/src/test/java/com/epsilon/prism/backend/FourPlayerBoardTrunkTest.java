package com.epsilon.prism.backend;

import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.model.ModelShapes;
import com.epsilon.prism.model.PrismShape;
import org.testng.annotations.Test;

public class FourPlayerBoardTrunkTest {
  // 固定局面・種 76 で測った、HIP の CPU の FP32 に対する相対 RMS。
  private static final double BASELINE_RELATIVE_RMS = 0.0106323041;

  @Test(groups = "gpu")
  public void fullHistoryScoresMatchCpu() {
    BoardTrunkScores.verify(Variant.TENHOU_4P, new PrismShape.V4(), BASELINE_RELATIVE_RMS);
  }

  @Test(groups = "gpu", dataProvider = "boardArms", dataProviderClass = ModelShapes.class)
  public void batchingKeepsRowsBitwise(PrismShape shape) {
    BoardTrunkScores.verifyBatching(Variant.TENHOU_4P, shape);
  }

  /** 幅 512 の推論カーネルは、静的な共有メモリが 64 KB のバックエンドだけが持つ。 */
  @Test(groups = "rocm")
  public void largeBoardBatchingKeepsRowsBitwise() {
    BoardTrunkScores.verifyBatching(Variant.TENHOU_4P, ModelShapes.LARGE_BOARD);
  }
}
