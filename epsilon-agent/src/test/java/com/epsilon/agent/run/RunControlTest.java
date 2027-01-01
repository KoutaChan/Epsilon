package com.epsilon.agent.run;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.run.Request.At;
import java.nio.file.Files;
import java.time.Duration;
import java.util.List;
import org.testng.annotations.AfterMethod;
import org.testng.annotations.BeforeMethod;
import org.testng.annotations.Test;

/** 自分で子のプロセスを起こす JVM が、区切りを付ける前に要求を見る口を確かめる。 */
public class RunControlTest {

  private static final SafePoint WAITING = SafePoint.waiting("train");
  private static final SafePoint ITERATION = SafePoint.iteration();

  private RunDirectory run;
  private ControlRequests requests;
  private boolean signalled;
  private RunControl control;

  @BeforeMethod
  public void open() throws Exception {
    run = new RunDirectory(Files.createTempDirectory("run-control"));
    requests = new ControlRequests(run);
    signalled = false;
    control = control(null);
  }

  private RunControl control(Duration limit) {
    return RunControl.open(run, null, () -> signalled, limit, Duration.ofMillis(1));
  }

  @AfterMethod(alwaysRun = true)
  public void delete() throws Exception {
    DurableFiles.delete(run.root());
  }

  @Test
  public void aDueStopIsLeftForTheCheckToObey() throws Exception {
    assertFalse(control.due(ITERATION));
    ControlRequest stop = requests.submit(new Request.Stop(At.ITERATION));
    assertFalse(control.due(WAITING));
    assertTrue(control.due(ITERATION));
    assertEquals(requests.pending(), List.of(stop));
    assertEquals(control.check(ITERATION).orElseThrow().ending(), Ending.STOPPED);
    assertEquals(requests.pending(), List.of());
    assertTrue(requests.stopped());
    assertTrue(control.due(WAITING));
    requests.clearStopped();
    assertFalse(requests.stopped());
  }

  @Test
  public void aResumedPauseIsNoLongerDue() throws Exception {
    requests.submit(new Request.Pause("COLLECT"));
    assertFalse(control.due(WAITING));
    requests.submit(new Request.Pause(null));
    assertTrue(control.due(WAITING));
    requests.submit(new Request.Resume());
    assertFalse(control.due(WAITING));
    assertEquals(requests.pending(), List.of());
  }

  @Test
  public void aSignalIsDueAtTheNextSafePoint() throws Exception {
    assertFalse(control.due(WAITING));
    signalled = true;
    assertTrue(control.due(WAITING));
  }

  @Test
  public void theTimeLimitEndsAPause() throws Exception {
    requests.submit(new Request.Pause(null));
    var limited = control(Duration.ofMillis(50));
    assertEquals(limited.check(SafePoint.launch()).orElseThrow().ending(), Ending.LIMIT);
    assertTrue(limited.due(WAITING));
    assertFalse(requests.stopped());
    assertEquals(requests.pending().size(), 1);
  }
}
