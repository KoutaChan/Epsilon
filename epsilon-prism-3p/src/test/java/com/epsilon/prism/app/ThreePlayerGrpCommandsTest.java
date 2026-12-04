package com.epsilon.prism.app;

import com.epsilon.agent.app.Exit;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.Main;
import com.epsilon.prism.grp.GrpFiles;
import com.epsilon.prism.run.Snapshot;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.regex.Pattern;
import org.testng.Assert;
import org.testng.annotations.AfterMethod;
import org.testng.annotations.BeforeMethod;
import org.testng.annotations.Test;

/**
 * 三人打ちの run で GRP を測るコマンドのテスト。grp-sigma は確定済みのコホートの半荘の記録から σ の係数を測り、決めた σ で点を動かした
 * 記録からはその σ が戻ってくる。grp-trust は、点数だけで決まる Φ で集めたコホートで候補を学習し、関門用の半荘で 2 SE の判定に要る半荘の
 * 数を出す（乱数の種が同じなら出力も同じ）。勧める trustGames は、候補を学習した半荘の数から決めた学び直しの範囲の半荘の数で、1 コホートの
 * 半荘が判定に足りるときだけ勧める。三人打ちで点数のなめらかな関数を Φ にする設定は、settings check で問題として報告される。
 */
public class ThreePlayerGrpCommandsTest {

  private static final Variant THREE = Variant.TENHOU_3P;

  /** 決めた σ の係数（点）。 */
  private static final double SIGMA = 8_000;

  /** 半荘の最終の点数の組。 */
  private static final int[] FINALS = {50_000, 35_000, 20_000};

  private Path run;
  private GrpFiles files;

  @BeforeMethod
  public void createRun() throws IOException {
    run = Files.createTempDirectory("prism-3p-grp-commands");
    files = new GrpFiles(run);
  }

  @AfterMethod(alwaysRun = true)
  public void deleteRun() throws IOException {
    Snapshot.deleteTree(run);
  }

  /** コマンドを実行した結果（終了コードと標準出力）。 */
  private record Ran(int exit, String out) {}

  private static Ran prism(String... arguments) {
    PrintStream saved = System.out;
    ByteArrayOutputStream captured = new ByteArrayOutputStream();
    int exit;
    System.setOut(new PrintStream(captured, true, StandardCharsets.UTF_8));
    try {
      exit = Main.run(arguments);
    } finally {
      System.setOut(saved);
    }
    return new Ran(exit, captured.toString(StandardCharsets.UTF_8));
  }

  private static final Pattern SIGMA_LINE =
      Pattern.compile(
          "TENHOU_3P over (\\d+) cohorts \\((\\d+)\\.\\.(\\d+)\\), (\\d+) games, (\\d+) seat-hands:"
              + " sigma per hand ([0-9.]+) \\(in use: none\\)");

  /** 三人打ちで点数のなめらかな関数を Φ にすると、settings check で問題になる（終了コード 4）。点数の順位と、自分の GRP の既定の設定は問題ない。 */
  @Test
  public void settingsCheckRefusesThreePlayerScoreSmooth() throws Exception {
    Assert.assertEquals(check("rank.toml", "[phi]\nsource = \"SCORE_RANK\"\n"), Exit.OK.code());
    Assert.assertEquals(check("self.toml", "[phi]\nsource = \"SELF_GRP\"\n"), Exit.OK.code());
    Assert.assertEquals(
        check("smooth.toml", "[phi]\nsource = \"SCORE_SMOOTH\"\n"), Exit.PROBLEMS.code());
    Assert.assertEquals(
        check(
            "self-smooth.toml",
            "[phi]\nsource = \"SELF_GRP\"\n\n[phi.start]\nkind = \"SCORE_SMOOTH\"\n"),
        Exit.PROBLEMS.code());
  }

  private int check(String name, String body) throws IOException {
    Path file =
        Files.writeString(run.resolve(name), body + "\n[run]\nvariant = \"TENHOU_3P\"\nseed = 1\n");
    return prism("settings", "check", "--settings", file.toString()).exit();
  }

  private static final Pattern HELD =
      Pattern.compile(
          "held out: (\\d+) games with hand ends, ([0-9.]+) hand ends per game, paired MSE"
              + " candidate - used ([-+][0-9.]+) \\(SE ([0-9.]+), z [-+][0-9.]+\\), bootstrap SD"
              + " ([0-9.]+) over (\\d+) resamples");

  private static final Pattern SPLIT =
      Pattern.compile(": (\\d+) games learned from scratch \\([^)]*\\), (\\d+) games held out");

  private static final Pattern JUDGMENT =
      Pattern.compile(
          "2 SE judgment: (\\d+) games at the line, (\\d+) games with 95% power, counted in the"
              + " cohort after the refit range \\(a cohort of the range has (\\d+)\\); the"
              + " candidate learned from (\\d+) games of the range; suggested trustGames (\\d+)"
              + " \\(the run has 64\\)");

  private static final Pattern SUGGESTED =
      Pattern.compile("suggested trustGames (\\S+) \\(the run has 64\\)");
}
