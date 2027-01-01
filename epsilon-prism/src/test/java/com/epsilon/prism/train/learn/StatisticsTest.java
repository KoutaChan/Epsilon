package com.epsilon.prism.train.learn;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;

import com.epsilon.base.torch.Torch;
import java.util.List;
import org.testng.annotations.Test;

public class StatisticsTest {
  @Test
  public void reportsPoolCountsBeforeAveragingAndResetAfterReading() {
    try (var owner = Torch.cpu()) {
      var first = new Statistics(owner);
      first.count(3, 2, 3);
      first.sums.set(new float[] {2, 4, 6, -3, -2, -1, 3, 2, 1, -2, -4, -6});
      first.advance(256);
      var second = new Statistics(owner);
      second.count(2, 2, 1);
      second.sums.set(new float[] {6, 4, 2, -3, -2, -1, 0, 0, 0, 0, 0, 0});
      var total = new Statistics.Total();
      first.collect(total);
      second.collect(total);
      var report = total.report();
      assertEquals(report.fresh(), new Report.Scores(4, 2, 2, 2));
      assertEquals(report.reused(), new Report.Scores(1, 3, 2, 1));
      assertEquals(report.finish(), List.of(2., 2., 2.));
      assertFalse(report.describe().contains("\n"));
      var empty = new Statistics.Total();
      first.collect(empty);
      second.collect(empty);
      assertEquals(empty.report().fresh().rows(), 0L);
      assertEquals(empty.report().reused().ranks(), 0.);
    }
  }
}
