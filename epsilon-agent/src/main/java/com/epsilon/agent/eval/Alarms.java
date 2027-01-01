package com.epsilon.agent.eval;

import com.epsilon.agent.eval.Alarm.Handling;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.agent.run.RunDirectory;
import com.epsilon.agent.settings.Node;
import com.epsilon.agent.settings.RecordFile;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/** 王者との決闘で「悪い」が出たときのアラート。決闘ごとの結果と、続いた回数に応じた扱いを記録する。 */
public final class Alarms {

  private static final Logger LOG = LoggerFactory.getLogger(Alarms.class);

  private Alarms() {}

  /**
   * 王者との決闘の判定を 1 つ当てた後の、「悪い」が続いた回数。
   *
   * @param before 前の決闘までに悪いが続いた回数
   * @param verdict この決闘の判定
   * @return 悪いなら 1 増やした数、ほかの判定なら 0
   */
  public static int streak(int before, Verdict verdict) {
    if (before < 0) {
      throw new IllegalArgumentException("Worse streak must be non-negative: " + before);
    }
    return verdict == Verdict.WORSE ? before + 1 : 0;
  }

  /**
   * 王者との決闘が「悪い」なら 1 件、設定の回数以上続いていれば続いたことも加えて 2 件を返す。
   *
   * @param better 候補が良い向きを正とした決闘の平均と区間
   * @param streak この決闘を含めて「悪い」が続いた回数
   */
  public static List<Alarm> championDuel(
      String job,
      int version,
      Verdict verdict,
      Estimate better,
      int streak,
      OnWorseSettings onWorse) {
    Objects.requireNonNull(onWorse, "onWorse");
    if (onWorse.streak() < 1) {
      throw new IllegalArgumentException("Worse streak must be positive: " + onWorse.streak());
    }
    if (verdict == Verdict.WORSE ? streak < 1 : streak != 0) {
      throw new IllegalArgumentException(
          "A " + verdict + " duel cannot leave a worse streak of " + streak);
    }
    if (verdict != Verdict.WORSE) return List.of();
    Alarm worse = Alarm.of(job, version, Signal.CHAMPION_WORSE, better, Handling.REPORT);
    if (streak < onWorse.streak()) return List.of(worse);
    Handling handling = onWorse instanceof OnWorseSettings.Pause ? Handling.PAUSE : Handling.REPORT;
    return List.of(worse, Alarm.of(job, version, Signal.WORSE_STREAK, better, handling));
  }

  /**
   * アラートを書く。同じ名前の行がもうあれば書かない（落ちた後に当て直しても 1 度と同じ）。
   *
   * @param alarms 書くアラート（この順に書く）
   */
  public static void write(RunDirectory run, List<Alarm> alarms) throws IOException {
    Path file = run.report(Alarm.FILE);
    for (Alarm alarm : alarms) {
      if (DurableFiles.appendOnce(
          file, "alarm", new Node.Text(alarm.alarm(), "alarm"), RecordFile.tree(alarm))) {
        LOG.warn(
            "Alarm {} at version {}: {} [{}, {}] ({})",
            alarm.signal(),
            alarm.version(),
            String.format(Locale.ROOT, "%.4f", alarm.estimate().mean()),
            String.format(Locale.ROOT, "%.4f", alarm.estimate().low()),
            String.format(Locale.ROOT, "%.4f", alarm.estimate().high()),
            alarm.handling());
      }
    }
  }
}
