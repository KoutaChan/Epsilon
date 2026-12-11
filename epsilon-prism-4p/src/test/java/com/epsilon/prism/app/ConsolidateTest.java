package com.epsilon.prism.app;

import ai.djl.Model;
import com.epsilon.agent.app.Exit;
import com.epsilon.agent.run.Ending;
import com.epsilon.agent.run.Jars;
import com.epsilon.agent.run.RunDirectory;
import com.epsilon.agent.run.Runner;
import com.epsilon.agent.run.SettingsRow;
import com.epsilon.agent.run.SettingsRows;
import com.epsilon.agent.settings.RecordFile;
import com.epsilon.prism.Main;
import com.epsilon.prism.TestSettings;
import com.epsilon.prism.core.CrnSeeds;
import com.epsilon.prism.learn.Fit;
import com.epsilon.prism.model.PrismNetwork;
import com.epsilon.prism.run.Consolidated;
import com.epsilon.prism.run.LearnReport;
import com.epsilon.prism.run.PrismRun;
import com.epsilon.prism.run.PrismStep;
import com.epsilon.prism.run.Snapshot;
import com.epsilon.prism.settings.ConsolidateSettings;
import com.epsilon.prism.settings.PrismSettings;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;
import org.testng.Assert;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/**
 * まとめ直しのテスト（CPU）。周期 2・たどり直すコホート 2 の小さな系譜を回し、次の約束を確かめる。
 *
 * <ul>
 *   <li>切の設定、境目でない反復、王者へ戻した反復では、反復の始めのネットワークは今までと同じ（始めのバージョンの learnFrom）。
 *   <li>教師の式は TEMPO と同じ。コホートを学んだ反復の始めのネットワークから、その反復の学習率の倍率と乱数の種でたどり直すと、その反復が
 *       公開した重みとビットまで同じになる（帳簿の補正・K′・アンカー・行の選び方がその反復と同じ）。
 *   <li>帳簿の補正は、反復ごとの報告から、その反復が掛けた腕で作り直す。報告の行が無いか、根の係数のモデルが無いときは、ほかの教師に
 *       替えずに止まる。
 *   <li>たどり直すコホートを古い順にたどる。学習率のピークと下限は fit.consolidate.lrScale 倍（既定は 1 倍）で、最後のコホートの下限だけ、
 *       そのコホートを学んだ反復の倍率まで下げる。
 *   <li>コホートの境目で止めて呼び直しても、止めずに回したものと重みがビットまで同じ。
 *   <li>境目の反復は、まとめ直したネットワークが無ければ学習の段で止まり、あればそこから学ぶ。
 * </ul>
 */
public class ConsolidateTest {

  /** {@code LearnStep} が行を並べ替える乱数の種のソルト。 */
  private static final int LEARN_SALT = 4;

  static String[] lineage(String... more) {
    return TestSettings.cpuLineage(
        TestSettings.concat(
            new String[] {
              "phi.source=SCORE_RANK",
              "schedule.cohorts=[{from = 1, games = 4}]",
              "schedule.iterations=3",
              "fit.maxSteps=6",
              "noise.tempo.gain=0.02",
              "noise.ledger.mode=APPLY",
              "noise.ledger.minRowsPerColumn=1",
              "noise.ledger.calibration.mode=APPLY",
              "noise.ledger.rootCoefficients.mode=SHADOW"
            },
            more));
  }

  @Test
  public void iterationsStartFromTheSnapshotUnlessAConsolidationIsDue() throws Exception {
    Path root = Files.createTempDirectory("prism-consolidate-start");
    try {
      RunDirectory run = new RunDirectory(root);
      PrismSettings off = TestSettings.of(lineage());
      PrismSettings on =
          TestSettings.of(
              lineage(
                  "fit.consolidate.enabled=true",
                  "fit.consolidate.period=2",
                  "fit.consolidate.window=2"));
      for (int t = 1; t <= 9; t++) {
        Path snapshot = Snapshot.net(run.snapshot(t), off.memory().learnFrom());
        Assert.assertEquals(Consolidated.start(run, off, t, t), snapshot, "off, iteration " + t);
        Assert.assertFalse(Consolidated.due(off, t, t));
        boolean boundary = t >= 3 && t % 2 == 1;
        Assert.assertEquals(Consolidated.due(on, t, t), boundary, "iteration " + t);
        if (!boundary) Assert.assertEquals(Consolidated.start(run, on, t, t), snapshot);
      }
      Assert.assertFalse(Consolidated.due(on, 5, 3), "a rolled back iteration is not consolidated");
      Assert.assertEquals(
          Consolidated.start(run, on, 5, 3),
          Snapshot.net(run.snapshot(3), on.memory().learnFrom()));
      Assert.assertThrows(IllegalStateException.class, () -> Consolidated.start(run, on, 3, 3));
      Files.createDirectories(Consolidated.student(run, 3));
      Assert.assertEquals(Consolidated.start(run, on, 3, 3), Consolidated.student(run, 3));
    } finally {
      Snapshot.deleteTree(root);
    }
  }

  /** まとめ直しを回すアーム（形と、たどり直しの学習率に掛ける倍率）。 */
  @DataProvider
  public static Object[][] shapes() {
    return new Object[][] {{"V2", "1.0"}, {"V4", "1.0"}, {"V4", "0.5"}};
  }

  @Test(groups = "slow", timeOut = 3_600_000, dataProvider = "shapes")
  public void consolidationRetracesTheWindowWithEachCohortsTeacherAndFeedsTheNextIteration(
      String shape, String lrScale) throws Exception {
    retraces(
        lineage(
            "fit.consolidate.enabled=true",
            "fit.consolidate.period=2",
            "fit.consolidate.window=2",
            "fit.consolidate.lrScale=" + lrScale,
            "network.shape=" + shape),
        true);
  }

  /**
   * 周期 2・たどり直すコホート 2 の系譜で、まとめ直しの約束を確かめる。
   *
   * @param settings 系譜の設定（3 反復、まとめ直しは周期 2・たどり直すコホート 2）
   * @param exact 学習がビットまで再現するデバイスか（しないデバイスでは、重みの比べを省く）
   */
  static void retraces(String[] settings, boolean exact) throws Exception {
    Path root = Files.createTempDirectory("prism-consolidate");
    Path copy = Files.createTempDirectory("prism-consolidate-copy");
    try {
      PrismSettings created = TestSettings.create(root, settings);
      RunDirectory run = new RunDirectory(root);
      String[] command = {"consolidate", "--run", root.toString()};
      String[] check = {"consolidate", "--run", root.toString(), "--check", "true"};
      Assert.assertEquals(Main.run(command), Exit.OK.code(), "nothing is due before the run");
      Assert.assertEquals(train(run, 2), Ending.LIMIT);
      Assert.assertEquals(Main.run(check), Exit.PROBLEMS.code());
      Assert.assertFalse(Files.exists(Consolidated.part(run, 3)), "--check starts nothing");

      // 教師の式は TEMPO と同じ: 反復 2 を、その反復の学習率の倍率と乱数の種でたどり直すと、公開したバージョン 3 になる
      List<SettingsRow> rows = new SettingsRows(run).read();
      Consolidate.Pending pending = Consolidate.pending(run);
      Assert.assertEquals(pending.version(), 3);
      Assert.assertEquals(pending.first(), 1);
      Assert.assertEquals(pending.last(), 2);
      Consolidate.Pass second = Consolidate.Pass.of(2, iteration(run, 2), rows);
      Assert.assertEquals(
          second.gain(), learn(run, 2).getAsJsonObject("tempo").get("gain").getAsDouble());
      Assert.assertTrue(
          second.tempoScale() < 1, "the TEMPO rate is throttled: " + second.tempoScale());
      byte[] replayed =
          tempoStep(run, pending, second, ledger(run, 2), run.snapshot(2).resolve(Snapshot.MODEL));
      if (exact) {
        Assert.assertEquals(replayed, weights(run.snapshot(3).resolve(Snapshot.MODEL)));
      }
      Assert.assertFalse(
          Arrays.equals(replayed, weights(run.snapshot(2).resolve(Snapshot.MODEL))),
          "the iteration learned nothing");

      // 帳簿の補正は、その反復が掛けた腕で作り直し、作り直せなければ止まる
      for (int t = 1; t <= 2; t++) {
        Consolidate.Pass pass = Consolidate.Pass.of(t, iteration(run, t), rows);
        Assert.assertThrows(
            IOException.class, () -> Consolidate.correction(pass, null, pending.settings()));
        JsonObject broken = ledger(run, t);
        Assert.assertTrue(broken.has("roots"), broken.toString());
        JsonObject roots = broken.getAsJsonObject("roots");
        roots.addProperty("applied", true);
        roots.remove("model");
        roots.getAsJsonObject("status").addProperty("teacher", "ROOT");
        Assert.assertThrows(
            IOException.class, () -> Consolidate.correction(pass, broken, pending.settings()));
      }

      // 境目の反復は、まとめ直したネットワークが無ければ学習の段で止まる
      Exception missing = Assert.expectThrows(Exception.class, () -> train(run, null));
      Assert.assertTrue(missing.toString().contains("run consolidate"), missing.toString());
      Assert.assertFalse(Files.isDirectory(run.snapshot(4)));

      // コホートの境目で止めて呼び直しても、止めずに回したものと同じ
      copyTree(root, copy);
      Consolidate stopping = new Consolidate(root, null, false);
      Assert.assertEquals(
          stopping.consolidate(run, Consolidate.pending(run), () -> true).exit(), Exit.STOPPED);
      Consolidate.Report progress =
          RecordFile.read(
                  Consolidate.Report.class, Consolidated.part(run, 3).resolve(Consolidate.PROGRESS))
              .value();
      Assert.assertEquals(progress.cohorts().size(), 1);
      Assert.assertEquals(progress.cohorts().get(0).cohort(), 1);
      Assert.assertFalse(Files.isDirectory(Consolidated.directory(run, 3)));
      Assert.assertEquals(Main.run(check), Exit.PROBLEMS.code());
      Assert.assertEquals(Main.run(command), Exit.OK.code());
      Assert.assertEquals(Main.run(check), Exit.OK.code());
      Assert.assertFalse(Files.exists(Consolidated.part(run, 3)));
      Assert.assertEquals(
          Main.run(new String[] {"consolidate", "--run", copy.toString()}), Exit.OK.code());
      byte[] consolidated = weights(Consolidated.student(run, 3));
      if (exact) {
        Assert.assertEquals(consolidated, weights(Consolidated.student(new RunDirectory(copy), 3)));
      }
      Assert.assertFalse(
          Arrays.equals(consolidated, weights(run.snapshot(3).resolve(Snapshot.MODEL))),
          "the consolidation learned nothing");

      // たどり直すコホートを古い順にたどり、学習率は lrScale 倍（既定は 1 倍）、最後のコホートの下限だけ TEMPO の倍率まで下げる
      double scale = ((ConsolidateSettings.On) created.fit().consolidate()).lrScale();
      Consolidate.Report report =
          RecordFile.read(
                  Consolidate.Report.class,
                  Consolidated.directory(run, 3).resolve(Consolidated.REPORT))
              .value();
      Assert.assertEquals(report.version(), 3);
      Assert.assertEquals(report.first(), 1);
      Assert.assertEquals(report.last(), 2);
      Assert.assertEquals(report.cohorts().size(), 2);
      for (int t = 1; t <= 2; t++) {
        Consolidate.Retraced retraced = report.cohorts().get(t - 1);
        JsonObject learned = learn(run, t);
        Assert.assertEquals(retraced.cohort(), t);
        Assert.assertEquals(
            retraced.gain(), learned.getAsJsonObject("tempo").get("gain").getAsDouble());
        Assert.assertEquals(retraced.lrPeak(), created.fit().lrPeak() * scale);
        Assert.assertEquals(
            retraced.lrFloor(),
            created.fit().lrFloor() * (t == 2 ? Math.min(scale, second.tempoScale()) : scale));
        Assert.assertEquals(
            retraced.fit().steps(), learned.getAsJsonObject("fit").get("steps").getAsInt());
        Assert.assertTrue(retraced.fit().steps() > 0);
        Assert.assertEquals(
            retraced.teacher().reportName(),
            ledger(run, t).getAsJsonObject("calibration").get("applied").getAsString(),
            "cohort " + t);
      }

      // 境目の反復は、まとめ直したネットワークから学ぶ
      Assert.assertEquals(train(run, null), Ending.FINISHED);
      Consolidate.Pass third =
          Consolidate.Pass.of(3, iteration(run, 3), new SettingsRows(run).read());
      byte[] published = weights(run.snapshot(4).resolve(Snapshot.MODEL));
      if (exact) {
        Assert.assertEquals(
            tempoStep(run, pending, third, ledger(run, 3), Consolidated.student(run, 3)),
            published);
      }
      Assert.assertFalse(
          Arrays.equals(
              tempoStep(
                  run, pending, third, ledger(run, 3), run.snapshot(3).resolve(Snapshot.MODEL)),
              published),
          "iteration 3 did not learn from the consolidated network");
    } finally {
      Snapshot.deleteTree(root);
      Snapshot.deleteTree(copy);
    }
  }

  /**
   * コホートを、指定したネットワークから、それを学んだ反復と同じ学習率の倍率と乱数の種でたどり直し、学んだ後の重みを返す。
   *
   * @param start 始めのネットワークのディレクトリ
   */
  private static byte[] tempoStep(
      RunDirectory run,
      Consolidate.Pending pending,
      Consolidate.Pass pass,
      JsonObject ledger,
      Path start)
      throws Exception {
    Path work = Files.createTempDirectory("prism-consolidate-step");
    try (Model model = Fit.load(start, pending.machine().learner().networkDevices().primary())) {
      Consolidate.retrace(
          run,
          pass.learned(),
          pending.machine(),
          pass,
          Consolidate.correction(pass, ledger, pending.settings()),
          model,
          work.resolve("anchor"),
          pass.cohort(),
          pass.tempoScale(),
          pass.tempoScale(),
          CrnSeeds.derive(
              pass.learned().run().seed(), CrnSeeds.Domain.LEARN, pass.cohort(), LEARN_SALT));
      Path saved = work.resolve("model");
      ((PrismNetwork) model.getBlock()).save(saved);
      return weights(saved);
    } finally {
      Snapshot.deleteTree(work);
    }
  }

  /**
   * run の反復を回す。GPU の使用権を持つ JVM で回っても、ほかのプロセスの GPU の要求に譲らない呼び出しにする。
   *
   * @param stopAfter この呼び出しで閉じる反復の数の上限（無ければ null）
   */
  private static Ending train(RunDirectory run, Integer stopAfter) throws Exception {
    return new Runner<>(
            run, PrismRun.LINEAGE, new Runner.Options(Jars.running(), stopAfter, null, () -> false))
        .train();
  }

  private static byte[] weights(Path model) throws IOException {
    return Files.readAllBytes(model.resolve("weights.bin"));
  }

  /** reports の ledger.jsonl の、指定した反復の行。 */
  private static JsonObject ledger(RunDirectory run, int t) throws IOException {
    return line(run.report(LearnReport.LEDGER_LINES), t);
  }

  /** 指定した反復の報告の行。 */
  private static JsonObject iteration(RunDirectory run, int t) throws IOException {
    return line(run.report(RunDirectory.ITERATIONS), t);
  }

  /** 指定した反復の、学習の段の報告。 */
  private static JsonObject learn(RunDirectory run, int t) throws IOException {
    return iteration(run, t).getAsJsonObject("steps").getAsJsonObject(PrismStep.LEARN.name());
  }

  private static JsonObject line(Path file, int t) throws IOException {
    List<JsonObject> found = new ArrayList<>();
    for (String line : Files.readAllLines(file, StandardCharsets.UTF_8)) {
      if (line.isBlank()) continue;
      JsonObject parsed = JsonParser.parseString(line).getAsJsonObject();
      if (parsed.get("iteration").getAsInt() == t) found.add(parsed);
    }
    Assert.assertEquals(found.size(), 1, file + " iteration " + t);
    return found.get(0);
  }

  private static void copyTree(Path from, Path to) throws IOException {
    try (Stream<Path> paths = Files.walk(from)) {
      for (Path path : (Iterable<Path>) paths::iterator) {
        Path target = to.resolve(from.relativize(path).toString());
        if (Files.isDirectory(path)) Files.createDirectories(target);
        else Files.copy(path, target);
      }
    }
  }
}
