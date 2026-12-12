package com.epsilon.reviewer.api;

import com.epsilon.agent.policy.ModelFamilies;
import com.epsilon.agent.policy.Series;
import com.epsilon.reviewer.FixtureFamily;
import com.epsilon.reviewer.StoredResults;
import com.epsilon.reviewer.TestFiles;
import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.id.ResultId;
import com.epsilon.reviewer.json.Json;
import com.epsilon.reviewer.model.ModelKey;
import com.epsilon.reviewer.store.StoreLayout;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.testng.Assert;
import org.testng.annotations.Test;

/**
 * モデルが学んだ報酬が、モデルの一覧と解析結果の文書のモデルの情報に出ることを確かめる。報酬は、チェックポイントが持つものと、
 * models.json に書いたものの両方で確かめる。報酬の無いモデルの一覧の項目と文書は今までの形のままで、meta.json・履歴・解析を受け付けた
 * 応答のモデルの情報は、報酬があっても変わらない。
 */
public class ModelRewardTest {
  private static final String TENHOU =
      "{\"unit\":\"TENHOU_PT\",\"scale\":135.0,\"ranks\":[90.0,45.0,0.0,-135.0]}";
  private static final String RANK =
      "{\"unit\":\"RANK\",\"scale\":1.5,\"ranks\":[1.5,0.5,-0.5,-1.5]}";

  @Test
  public void theRewardReachesTheCatalogAndTheDocument() throws IOException {
    Path directory = TestFiles.directory("reviewer-reward-");
    try {
      checkpoint(directory, "learned", TENHOU);
      checkpoint(directory, "plain", null);
      Path models = directory.resolve("models.json");
      Files.writeString(
          models,
          "{\"models\":["
              + model("learned", Series.PRISM, "learned", null)
              + ","
              + model(
                  "written",
                  Series.PRISM,
                  "plain",
                  "{\"unit\":\"RANK\",\"scale\":1.5,\"ranks\":[1.5,0.5,-0.5,-1.5]}")
              + ","
              + model("silent", Series.PRISM, "plain", null)
              + ","
              + model("policy", FixtureFamily.SERIES, "learned", null)
              + "]}");
      var config =
          new ReviewerConfig(
              directory.resolve("data"),
              models,
              TestReviewer.SETTINGS,
              ModelFamilies.of(List.of(new FixtureFamily(), new FixtureFamily(Series.PRISM))));
      try (Reviewer reviewer = Reviewer.open(config)) {
        JsonArray catalog = parse(Json.write(reviewer.models())).getAsJsonArray("models");
        Assert.assertEquals(catalog.get(0).toString(), entry("learned", TENHOU));
        Assert.assertEquals(catalog.get(1).toString(), entry("written", RANK));
        Assert.assertEquals(catalog.get(2).toString(), entry("silent", null));
        Assert.assertEquals(catalog.get(3).toString(), entry("policy", null));
        assertAnalysis(reviewer, config.data(), "learned", TENHOU);
        assertAnalysis(reviewer, config.data(), "written", RANK);
        assertAnalysis(reviewer, config.data(), "silent", null);
        assertAnalysis(reviewer, config.data(), "policy", null);
      }
    } finally {
      TestFiles.delete(directory);
    }
  }

  /**
   * モデルで解析し、文書のモデルの情報が報酬を持つ（{@code reward} が null なら持たない）ことを確かめる。meta.json と履歴のモデルの情報は
   * 報酬を持たない。
   */
  private static void assertAnalysis(Reviewer reviewer, Path data, String modelId, String reward) {
    ResultId id = TestReviewer.analyze(reviewer, TestReviewer.OWNER, new ModelKey(modelId, "r1"));
    String info = info(modelId);
    String document =
        new String(
            StoredResults.gunzip(StoredResults.read(data, id, StoreLayout.DOCUMENT)),
            StandardCharsets.UTF_8);
    String expected = reward == null ? info : info.replace("}", ",\"reward\":" + reward + "}");
    Assert.assertTrue(
        document.contains("\"model\":" + expected + ",\"record\":"),
        document.substring(0, Math.min(document.length(), 400)));
    JsonObject meta = parse(StoredResults.read(data, id, StoreLayout.META));
    Assert.assertEquals(meta.getAsJsonObject("model").toString(), info);
    String history = new String(Json.write(reviewer.history(TestReviewer.OWNER)));
    Assert.assertTrue(history.contains("\"model\":" + info + "}"), history);
    Assert.assertFalse(history.contains("reward"), history);
  }

  /** モデルの情報（報酬なし）の JSON。 */
  private static String info(String modelId) {
    return "{\"modelId\":\""
        + modelId
        + "\",\"revision\":\"r1\",\"displayName\":\"Fixture\",\"version\":\"1\"}";
  }

  /** 一覧の項目の JSON。 */
  private static String entry(String modelId, String reward) {
    return info(modelId)
        .replace(
            "}",
            ",\"seats\":4,\"available\":true"
                + (reward == null ? "" : ",\"reward\":" + reward)
                + "}");
  }

  /** models.json の項目 1 つ。 */
  private static String model(String modelId, Series series, String checkpoint, String reward) {
    return "{\"modelId\":\""
        + modelId
        + "\",\"revision\":\"r1\",\"displayName\":\"Fixture\",\"version\":\"1\",\"series\":\""
        + series.id()
        + "\",\"variant\":\"TENHOU_4P\",\"checkpoint\":\""
        + checkpoint
        + "\""
        + (reward == null ? "" : ",\"reward\":" + reward)
        + "}";
  }

  /** テスト用のチェックポイントを作る。報酬を渡せば、チェックポイントに持たせる。 */
  private static void checkpoint(Path directory, String name, String reward) throws IOException {
    Path checkpoint = Files.createDirectories(directory.resolve(name));
    Files.writeString(checkpoint.resolve("weights.bin"), "fixture");
    if (reward != null) Files.writeString(checkpoint.resolve(FixtureFamily.REWARD), reward);
  }

  private static JsonObject parse(byte[] json) {
    return JsonParser.parseString(new String(json, StandardCharsets.UTF_8)).getAsJsonObject();
  }
}
