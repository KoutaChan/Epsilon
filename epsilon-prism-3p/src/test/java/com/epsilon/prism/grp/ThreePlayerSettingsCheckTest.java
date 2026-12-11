package com.epsilon.prism.grp;

import com.epsilon.agent.app.Exit;
import com.epsilon.prism.Main;
import com.epsilon.prism.run.Snapshot;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import org.testng.Assert;
import org.testng.annotations.AfterMethod;
import org.testng.annotations.BeforeMethod;
import org.testng.annotations.Test;

/** 三人打ちの設定の確かめ（settings check）での Φ のテスト。点数のなめらかな関数を Φ にする設定は問題として報告される。 */
public class ThreePlayerSettingsCheckTest {

  private Path directory;

  @BeforeMethod
  public void createDirectory() throws IOException {
    directory = Files.createTempDirectory("prism-3p-settings-check");
  }

  @AfterMethod(alwaysRun = true)
  public void deleteDirectory() throws IOException {
    Snapshot.deleteTree(directory);
  }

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

  /** 渡した本文に三人打ちのルールと乱数の種を足した設定ファイルを書き、settings check の終了コードを返す。 */
  private int check(String name, String body) throws IOException {
    Path file =
        Files.writeString(
            directory.resolve(name), body + "\n[run]\nvariant = \"TENHOU_3P\"\nseed = 1\n");
    return Main.run(new String[] {"settings", "check", "--settings", file.toString()});
  }
}
