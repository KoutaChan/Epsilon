package com.epsilon.prism.train;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertTrue;

import com.epsilon.prism.train.Schedule.Phase;
import java.util.List;
import org.testng.annotations.Test;

/** 公開の区切りは初めは短く、だんだん延びる。学習率は、区切りの終わりに下げ切る。 */
public class ScheduleTest {

  private static final int ROWS = 10;

  private static ScheduleSettings settings(long until) {
    return new ScheduleSettings(List.of(2, 5), 100, 2, 1000, .5, .25, .5, .01, 400, .5, until);
  }

  @Test
  public void phasesGrowFromStepsToCycles() {
    var schedule = new Schedule(settings(0), ROWS);
    var ends = new long[10];
    long start = 0;
    for (int i = 0; i < ends.length; i++) {
      Phase phase = schedule.next(i, start);
      assertEquals(phase.start(), start);
      assertEquals(phase.cycle(), start >= 100);
      start = phase.end();
      ends[i] = start;
    }
    // 歩の数で区切る間、倍々に延びる間、1000 行ごと、それまでの半分ずつの順に替わる。
    assertEquals(ends, new long[] {20, 70, 120, 240, 480, 960, 1920, 2920, 4380, 6570});
    assertFalse(schedule.finished(Long.MAX_VALUE));
  }

  @Test
  public void theLastPhaseEndsWhereTrainingEnds() {
    var schedule = new Schedule(settings(1500), ROWS);
    assertEquals(schedule.next(6, 960).end(), 1500);
    assertFalse(schedule.finished(1499));
    assertTrue(schedule.finished(1500));
    assertEquals(schedule.steps(1400, 8), 8);
    assertEquals(schedule.steps(1455, 8), 5);
    assertEquals(schedule.steps(1500, 8), 0);
    assertEquals(new Schedule(settings(0), ROWS).steps(Long.MAX_VALUE, 8), 8);
  }

  @Test
  public void rateHoldsThenFallsWithinAPhase() {
    var schedule = new Schedule(settings(0), ROWS);
    Phase phase = new Phase(100, 200, .5, true);
    assertEquals(schedule.scale(phase, 110), 1.);
    assertFalse(phase.falls(150));
    assertTrue(phase.falls(160));
    assertEquals(schedule.scale(phase, 175), .1, 1e-12);
    assertEquals(schedule.scale(phase, 200), .01, 1e-12);
    // 行数が区切りを越えても、下げ切った値のまま。
    assertEquals(schedule.scale(phase, 209), .01, 1e-12);
  }

  @Test
  public void rateFallsWithTheRowsRead() {
    var schedule = new Schedule(settings(0), ROWS);
    assertEquals(schedule.scale(new Phase(0, 1000, .5, true), 400), 1.);
    assertEquals(schedule.scale(new Phase(1600, 9600, .5, true), 1600), .5, 1e-12);
  }
}
