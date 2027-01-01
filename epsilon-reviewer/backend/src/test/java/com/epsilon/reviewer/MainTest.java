package com.epsilon.reviewer;

import com.epsilon.agent.app.App;
import com.epsilon.agent.settings.Layer;
import com.epsilon.agent.settings.Settings;
import com.epsilon.reviewer.analysis.AnalysisSettings;
import com.epsilon.reviewer.api.ReviewerSettings;
import com.google.gson.JsonObject;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.io.PrintStream;
import java.net.URI;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.testng.Assert;
import org.testng.annotations.AfterMethod;
import org.testng.annotations.BeforeMethod;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** コマンド行と、デスクトップアプリの子プロセスとしての起動。 */
public class MainTest {
  private static final String MODELS =
      """
      {"models":[{"modelId":"rules","revision":"r1","displayName":"Rules","version":"1",
      "series":"rulebot","variant":"TENHOU_4P"}]}
      """;

  private TestFolder folder;

  @BeforeMethod
  public void create() {
    folder = TestFolder.create();
  }

  @AfterMethod(alwaysRun = true)
  public void delete() {
    folder.close();
  }

  @Test
  public void everySettingHasADefault() {
    Assert.assertEquals(
        serve(""), new Main.Serve("127.0.0.1", 8080, null, null, Path.of("reviewer-data"), null));
    Assert.assertEquals(
        TestReviewer.SETTINGS,
        new ReviewerSettings(
            new ReviewerSettings.Server(2, 60, 120, 512), new AnalysisSettings(4, null, 16, 24)));
  }

  @DataProvider
  public Object[][] origins() {
    return new Object[][] {
      {"", "http://127.0.0.1:8080"},
      {"host = \"::1\"", "http://[::1]:8080"},
      {"host = \"0.0.0.0\"\norigin = \"https://reviewer.test/\"", "https://reviewer.test"},
      {"origin = \"http://reviewer.test:8097\"", "http://reviewer.test:8097"}
    };
  }

  @Test(dataProvider = "origins")
  public void theOriginIsWhatBrowsersOpen(String settings, String origin) {
    Assert.assertEquals(serve(settings).config().publicOrigin(8080), URI.create(origin));
  }

  @DataProvider
  public Object[][] wrongArguments() {
    return new Object[][] {
      {"--port", "0"},
      {"--port", "http"},
      {"--host", " "},
      {"--host", "0.0.0.0"},
      {"--origin", "ftp://reviewer.test"},
      {"--origin", "http://reviewer.test/path"},
      {"--origin", "http://user@reviewer.test"},
      {"--prot", "8097"},
      {"--set", "analysis.workers=0"},
      {"--set", "analysis.evaluators=0"},
      {"--set", "server.maxConection=8"}
    };
  }

  @Test(dataProvider = "wrongArguments")
  public void wrongArgumentsStopTheServerFromStarting(String name, String value) {
    Assert.assertEquals(run(new ByteArrayOutputStream(), "serve", name, value), 2);
  }

  @Test
  public void aWrongCatalogStopsTheServerFromStarting() {
    Path models = folder.write("models.json", MODELS.replace("rulebot", "robot"));
    Assert.assertEquals(
        run(
            new ByteArrayOutputStream(),
            "serve",
            "--data-dir",
            folder.path().resolve("data").toString(),
            "--models",
            models.toString()),
        2);
  }

  /** エンジンは、始められなければ理由をフレームで伝える。 */
  @Test
  public void anEngineThatCannotStartSaysWhy() {
    Path models = folder.write("models.json", MODELS.replace("rulebot", "robot"));
    var out = new ByteArrayOutputStream();
    Assert.assertEquals(
        run(
            out,
            "engine",
            "--data-dir",
            folder.path().resolve("data").toString(),
            "--models",
            models.toString()),
        1);
    JsonObject failed = header(out.toByteArray());
    Assert.assertEquals(failed.get("event").getAsString(), "failed");
    JsonObject error = failed.getAsJsonObject("error");
    Assert.assertEquals(error.get("code").getAsString(), "invalid_request");
    Assert.assertTrue(error.get("message").getAsString().contains("models[0].series"), "" + error);
    Assert.assertEquals(run(new ByteArrayOutputStream(), "engine"), 2);
  }

  /** デスクトップアプリからはパスを環境変数で受け取り、標準入力が閉じられたら終わる。 */
  @Test
  public void theDesktopEngineReadsItsEnvironment() throws IOException, InterruptedException {
    Path data = folder.path().resolve("解析 「結果」");
    Map<String, String> environment =
        Map.of(
            "EPSILON_REVIEWER_DATA", data.toString(),
            "EPSILON_REVIEWER_MODELS", folder.write("models.json", MODELS).toString(),
            "EPSILON_REVIEWER_LOGS", folder.path().toString());
    assertChild(environment, 0, "{\"event\":\"ready\"}");
    Assert.assertTrue(Files.isDirectory(data.resolve("results")));
    var incomplete = new HashMap<>(environment);
    incomplete.remove("EPSILON_REVIEWER_MODELS");
    assertChild(
        incomplete,
        1,
        "{\"event\":\"failed\",\"error\":{\"code\":\"invalid_request\","
            + "\"message\":\"EPSILON_REVIEWER_MODELS is not set.\"}}");
  }

  private void assertChild(Map<String, String> environment, int exit, String frame)
      throws IOException, InterruptedException {
    var builder =
        new ProcessBuilder(
            Path.of(System.getProperty("java.home"), "bin", "java").toString(),
            "-cp",
            System.getProperty("java.class.path"),
            StdioMain.class.getName());
    builder.environment().putAll(environment);
    Path errors = folder.path().resolve("errors.txt");
    Process process = builder.redirectError(errors.toFile()).start();
    process.getOutputStream().close();
    byte[] out = process.getInputStream().readAllBytes();
    Assert.assertEquals(process.waitFor(), exit, Files.readString(errors));
    Assert.assertEquals(header(out).toString(), frame);
  }

  /** 1 つ目のフレームのヘッダー。 */
  private static JsonObject header(byte[] frames) {
    return TestReviewer.json(Arrays.copyOfRange(frames, 4, 4 + ByteBuffer.wrap(frames).getInt()));
  }

  private static Main.Serve serve(String settings) {
    return Settings.section(
            Main.Serve.class,
            "serve",
            List.of(Layer.parse("test.toml", Layer.Source.FILE, "[serve]\n" + settings)))
        .value();
  }

  private static int run(OutputStream out, String... arguments) {
    return App.run(Main.application(), arguments, new PrintStream(out));
  }
}
