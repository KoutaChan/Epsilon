package com.epsilon.agent.eval;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertThrows;

import com.epsilon.agent.eval.Alarm.Handling;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.agent.run.RunDirectory;
import com.epsilon.agent.settings.RecordFile;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.testng.annotations.Test;

/** 王者との決闘の判定と、悪い判定が続いた回数から、報告と一時停止を決める。 */
public class AlarmsTest {

  private static final Estimate BAD = Estimate.of(-0.03, 0.005, 3);
  private static final OnWorseSettings REPORT = new OnWorseSettings.Report(2);
  private static final OnWorseSettings PAUSE = new OnWorseSettings.Pause(2);

  @Test
  public void theStreakCountsWorseDuelsAndAnyOtherVerdictResetsIt() {
    assertEquals(Alarms.streak(0, Verdict.WORSE), 1);
    assertEquals(Alarms.streak(2, Verdict.WORSE), 3);
    for (Verdict reset : new Verdict[] {Verdict.BETTER, Verdict.EVEN, Verdict.UNDECIDED}) {
      assertEquals(Alarms.streak(5, reset), 0, reset.toString());
    }
  }

  @Test
  public void aWorseStreakIsRaisedFromTheSetCountWhileItLasts() {
    Verdict[] verdicts = {Verdict.WORSE, Verdict.WORSE, Verdict.WORSE, Verdict.EVEN, Verdict.WORSE};
    List<List<Signal>> expected =
        List.of(
            List.of(Signal.CHAMPION_WORSE),
            List.of(Signal.CHAMPION_WORSE, Signal.WORSE_STREAK),
            List.of(Signal.CHAMPION_WORSE, Signal.WORSE_STREAK),
            List.of(),
            List.of(Signal.CHAMPION_WORSE));
    int streak = 0;
    for (int duel = 0; duel < verdicts.length; duel++) {
      int version = 10 + duel;
      streak = Alarms.streak(streak, verdicts[duel]);
      List<Alarm> raised =
          Alarms.championDuel(duel(version), version, verdicts[duel], BAD, streak, REPORT);
      assertEquals(raised.stream().map(Alarm::signal).toList(), expected.get(duel), "duel " + duel);
      for (Alarm alarm : raised) {
        assertEquals(alarm, Alarm.of(duel(version), version, alarm.signal(), BAD, Handling.REPORT));
      }
    }
  }

  @Test
  public void aPauseStreakAsksForAPause() {
    assertEquals(
        handlings(Alarms.championDuel(duel(5), 5, Verdict.WORSE, BAD, 1, PAUSE)),
        List.of(Handling.REPORT));
    assertEquals(
        handlings(Alarms.championDuel(duel(6), 6, Verdict.WORSE, BAD, 2, PAUSE)),
        List.of(Handling.REPORT, Handling.PAUSE));
  }

  @Test
  public void eachAlarmIsWrittenOnceAndReadBackInOrder() throws Exception {
    Path root = Files.createTempDirectory("agent-alarms");
    try {
      RunDirectory run = new RunDirectory(root);
      List<Alarm> duel = Alarms.championDuel(duel(4), 4, Verdict.WORSE, BAD, 2, PAUSE);
      Alarms.write(run, duel);
      Alarms.write(run, duel);
      List<String> lines = DurableFiles.lines(run.report(Alarm.FILE));
      assertEquals(
          lines.stream()
              .map(line -> RecordFile.read(Alarm.class, line, Alarm.FILE).value())
              .toList(),
          duel);
    } finally {
      DurableFiles.delete(root);
    }
  }

  @Test
  public void invalidInputsAreRejected() {
    assertThrows(IllegalArgumentException.class, () -> Alarms.streak(-1, Verdict.WORSE));
    assertThrows(
        IllegalArgumentException.class,
        () -> Alarms.championDuel(duel(1), 1, Verdict.WORSE, BAD, 0, REPORT));
    assertThrows(
        IllegalArgumentException.class,
        () -> Alarms.championDuel(duel(1), 1, Verdict.EVEN, BAD, 1, REPORT));
    assertThrows(
        IllegalArgumentException.class,
        () ->
            Alarms.championDuel(duel(1), 1, Verdict.WORSE, BAD, 1, new OnWorseSettings.Report(0)));
  }

  private static String duel(int version) {
    return RunDirectory.jobName(version, "champion");
  }

  private static List<Handling> handlings(List<Alarm> alarms) {
    return alarms.stream().map(Alarm::handling).toList();
  }
}
