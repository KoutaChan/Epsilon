package com.epsilon.reviewer.model;

import com.epsilon.agent.policy.ModelFamilies;
import com.epsilon.agent.policy.Series;
import com.epsilon.agent.settings.SettingsException;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.mahjong.rules.RewardUnit;
import com.epsilon.reviewer.FixtureFamily;
import com.epsilon.reviewer.TestFolder;
import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.json.Json;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import org.testng.Assert;
import org.testng.annotations.AfterClass;
import org.testng.annotations.BeforeClass;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

public class ModelCatalogTest {
  /** 四人打ちの PRISM。{@link #model} で、違う所だけを書き換えて使う。 */
  private static final String MODEL =
      """
      {'modelId':'four','revision':'r1','displayName':'Four','version':'1',
       'series':'epsilon-prism','variant':'TENHOU_4P','checkpoint':'weights'}
      """;

  private static final String REWARD =
      "{'unit':'TENHOU_PT','scale':135.0,'ranks':[90.0,45.0,0.0,-135.0]}";

  private final FixtureFamily family = new FixtureFamily(Series.PRISM);
  private TestFolder folder;

  @BeforeClass
  public void create() {
    folder = TestFolder.create();
    folder.write("weights/weights.bin", "weights");
    folder.write("rewarded/weights.bin", "weights");
    family.rewards.put(
        "rewarded", new RankReward(RewardUnit.TENHOU_PT, 135, List.of(90.0, 45.0, 0.0, -135.0)));
  }

  @AfterClass(alwaysRun = true)
  public void delete() {
    folder.close();
  }

  /** 画面に渡す一覧の JSON。使えないモデルも、そうと分かる形で載せる。 */
  @Test
  public void theViewListsEveryModel() throws IOException {
    ModelCatalog catalog =
        catalog(
            "[{'modelId':'three','revision':'r1'},{'modelId':'four','revision':'r2'}]",
            model("{'reward':" + REWARD + "}"),
            model("{'revision':'r2','checkpoint':'rewarded'}"),
            model("{'modelId':'three','variant':'TENHOU_3P','checkpoint':'missing'}"),
            model("{'modelId':'nano','series':'epsilon-nano'}"));
    Assert.assertEquals(
        new String(Json.write(catalog.view()), StandardCharsets.UTF_8),
        """
        {"models":[\
        {"modelId":"four","revision":"r1","displayName":"Four","version":"1","seats":4,\
        "available":true,\
        "reward":{"unit":"TENHOU_PT","scale":135.0,"ranks":[90.0,45.0,0.0,-135.0]}},\
        {"modelId":"four","revision":"r2","displayName":"Four","version":"1","seats":4,\
        "available":true,\
        "reward":{"unit":"TENHOU_PT","scale":135.0,"ranks":[90.0,45.0,0.0,-135.0]}},\
        {"modelId":"three","revision":"r1","displayName":"Four","version":"1","seats":3,\
        "available":false},\
        {"modelId":"nano","revision":"r1","displayName":"Four","version":"1","seats":4,\
        "available":false}],\
        "defaultModels":[{"modelId":"three","revision":"r1"},{"modelId":"four","revision":"r2"}]}\
        """);
    catalog.require(new ModelKey("four", "r1"));
    for (ModelKey unusable : List.of(new ModelKey("three", "r1"), new ModelKey("four", "r3")))
      TestReviewer.refused(ErrorCode.MODEL_UNAVAILABLE, () -> catalog.require(unusable));
  }

  @Test
  public void anOldResultUsesTheNewestVersionOfItsModel() throws IOException {
    ModelCatalog catalog =
        catalog(
            "[]",
            model("{}"),
            model("{'revision':'r2','checkpoint':'missing'}"),
            model("{'revision':'r3'}"));
    Map.of("r1", "r1", "r2", "r3", "r0", "r3")
        .forEach(
            (analysed, used) ->
                Assert.assertEquals(
                    catalog.successor(new ModelKey("four", analysed)), new ModelKey("four", used)));
    TestReviewer.refused(
        ErrorCode.MODEL_UNAVAILABLE, () -> catalog.successor(new ModelKey("five", "r1")));
  }

  @DataProvider
  public Object[][] invalid() {
    return new Object[][] {
      {"{'modelId':' '}", "modelId"},
      {"{'colour':'red'}", "colour"},
      {"{'variant':'TENHOU_5P'}", "variant"},
      {"{'series':'epsilon-other'}", "series"},
      {"{'series':'rulebot'}", "checkpoint"},
      {"{'checkpoint':null}", "checkpoint"},
      {"{'sha256':'ABC'}", "sha256"},
      {"{'options':{'device':'tpu'}}", "options.device"},
      {"{'options':{'maxBatch':0}}", "options.maxBatch"},
      {"{'options':{'temperature':0}}", "options.temperature"},
      {"{'series':'epsilon-nano','reward':" + REWARD + "}", "reward"},
      {"{'variant':'TENHOU_3P','reward':" + REWARD + "}", "reward.ranks"},
      {"{'checkpoint':'rewarded','reward':" + REWARD.replace("90.0", "75.0") + "}", "reward"}
    };
  }

  /** @param change 正しいモデルから書き換える所 */
  @Test(dataProvider = "invalid")
  public void aWrongModelIsNamedByItsPath(String change, String path) {
    assertProblem("[]", "models[1]." + path, model("{'modelId':'first'}"), model(change));
  }

  @Test
  public void modelsAndDefaultsAreUnique() {
    assertProblem("[]", "models[1] repeats the model four r1", model("{}"), model("{}"));
    assertProblem(
        "[{'modelId':'four','revision':'r9'}]",
        "defaultModels[0] names no model of the catalog",
        model("{}"));
    assertProblem(
        "[{'modelId':'four','revision':'r1'},{'modelId':'four','revision':'r2'}]",
        "defaultModels[1] is a second default model for TENHOU_4P",
        model("{}"),
        model("{'revision':'r2'}"));
  }

  private void assertProblem(String defaults, String problem, JsonObject... models) {
    SettingsException refused =
        Assert.expectThrows(SettingsException.class, () -> catalog(defaults, models));
    Assert.assertTrue(refused.getMessage().contains(problem), refused.getMessage());
  }

  private ModelCatalog catalog(String defaults, JsonObject... models) throws IOException {
    JsonObject json = new JsonObject();
    JsonArray list = new JsonArray();
    for (JsonObject model : models) list.add(model);
    json.add("models", list);
    json.add("defaultModels", TestReviewer.json("{'list':" + defaults + "}").get("list"));
    return ModelCatalog.load(
        folder.write("models.json", json.toString()), ModelFamilies.of(List.of(family)));
  }

  /** {@link #MODEL} の一部を書き換える。null を書いた所は消す。 */
  private static JsonObject model(String change) {
    JsonObject model = TestReviewer.json(MODEL);
    TestReviewer.json(change)
        .entrySet()
        .forEach(
            field -> {
              if (field.getValue().isJsonNull()) model.remove(field.getKey());
              else model.add(field.getKey(), field.getValue());
            });
    return model;
  }
}
