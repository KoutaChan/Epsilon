package com.epsilon.prism.app;

import ai.djl.engine.Engine;
import org.testng.SkipException;
import org.testng.annotations.Test;

/** まとめ直しを GPU の学習器（BFLOAT16）で回すテスト。約束は {@link ConsolidateTest#retraces} と同じで、重みのビットの比べだけを省く。 */
public class ConsolidateGpuTest {

  @Test(
      groups = "rocm",
      timeOut = 3_600_000,
      dataProvider = "shapes",
      dataProviderClass = ConsolidateTest.class)
  public void consolidationRetracesTheWindowOnTheGpuLearner(String shape, String lrScale)
      throws Exception {
    if (Engine.getInstance().getGpuCount() == 0) throw new SkipException("Requires a GPU");
    ConsolidateTest.retraces(
        ConsolidateTest.lineage(
            "fit.consolidate.enabled=true",
            "fit.consolidate.period=2",
            "fit.consolidate.window=2",
            "fit.consolidate.lrScale=" + lrScale,
            "network.shape=" + shape,
            "learner.devices=[\"gpu0\"]",
            "learner.precision=BFLOAT16"),
        false);
  }
}
