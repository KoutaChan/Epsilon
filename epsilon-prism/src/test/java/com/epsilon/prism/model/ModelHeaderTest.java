package com.epsilon.prism.model;

import static com.epsilon.mahjong.rules.Variant.TENHOU_3P;
import static com.epsilon.mahjong.rules.Variant.TENHOU_4P;
import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import com.epsilon.agent.run.DurableFiles;
import com.google.gson.Gson;
import com.google.gson.JsonObject;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import org.testng.annotations.Test;

public class ModelHeaderTest {
  private static final Gson JSON = new Gson();

  @Test(dataProvider = "models", dataProviderClass = SmallModel.class)
  public void headerNamesTheArchitectureAndRoundTripsItsShapeAndReward(SmallModel model)
      throws IOException {
    ModelHeader header = model.header();
    JsonObject json = json(header);
    assertEquals(json.get("inputSchema").getAsString(), header.format().fingerprint());
    JsonObject fields = json.getAsJsonObject("shape");
    String name = json.get("architecture").getAsString();
    switch (model.shape()) {
      case PrismShape.V2 v2 -> {
        assertEquals(name, "epsilon-prism-v2");
        assertFalse(fields.has("typed"));
        assertEquals(fields.get("depth").getAsInt(), v2.depth());
      }
      case PrismShape.V3 v3 -> {
        assertEquals(name, "epsilon-prism-v3");
        assertTrue(fields.getAsJsonObject("typed").get("reread").getAsBoolean());
        assertEquals(fields.get("depth").getAsInt(), v3.depth());
      }
      case PrismShape.V4 v4 -> {
        assertEquals(name, "epsilon-prism-v4");
        assertEquals(fields.get("networks").getAsInt(), v4.networks());
      }
    }
    assertEquals(read(json), header);
  }

  @Test
  public void typedLayersUnderTheV2NameDescribeV3EvenWithoutAReward() throws IOException {
    var header = new ModelHeader(SmallModel.V3.format(TENHOU_3P), SmallModel.V3, null);
    var json = json(header);
    json.addProperty("architecture", "epsilon-prism-v2");
    assertFalse(json.has("reward"));
    assertEquals(read(json), header);
  }

  @Test
  public void anUnknownArchitectureNamesTheRejectedArchitecture() {
    var json = json(new SmallModel(TENHOU_4P, SmallModel.V2).header());
    json.addProperty("architecture", "unknown-model");
    reject(json, "unknown architecture unknown-model");
  }

  @Test
  public void typedLayersRequireRereadingEventsAndThreeLayers() {
    var json = json(new SmallModel(TENHOU_4P, SmallModel.V3).header());
    var shape = json.getAsJsonObject("shape");
    shape.addProperty("depth", 2);
    reject(json, "unsupported shape");
    shape.addProperty("depth", 3);
    shape.getAsJsonObject("typed").addProperty("reread", false);
    reject(json, "unsupported shape");
  }

  @Test
  public void theNetworkCountIsBoundedBeforeAllocatingTheNetworks() throws IOException {
    var model = new SmallModel(TENHOU_4P, SmallModel.v4(16));
    var json = json(model.header());
    assertEquals(read(json), model.header());
    for (int invalid : new int[] {0, 17, Integer.MAX_VALUE}) {
      json.getAsJsonObject("shape").addProperty("networks", invalid);
      reject(json, "networks must be 1 to 16");
    }
  }

  @Test
  public void dimensionsCannotBeRoundedOrWrappedIntoRange() {
    var json = json(new SmallModel(TENHOU_4P, SmallModel.v4(1)).header());
    var shape = json.getAsJsonObject("shape");
    shape.addProperty("networks", 4_294_967_297L);
    expectThrows(IOException.class, () -> read(json));
    shape.addProperty("networks", 1.5);
    expectThrows(IOException.class, () -> read(json));
  }

  @Test
  public void evenAlignedWidthsMustFitTheModel() {
    for (String field : new String[] {"ffn", "candidate", "product", "river"}) {
      var json = json(new SmallModel(TENHOU_4P, SmallModel.v4(1)).header());
      json.getAsJsonObject("shape").addProperty(field, 1 << 30);
      reject(json, field);
    }
    var json = json(new SmallModel(TENHOU_4P, SmallModel.V2).header());
    var shape = json.getAsJsonObject("shape");
    shape.addProperty("hidden", PrismShape.MAX_WIDTH);
    shape.addProperty("gate", PrismShape.MAX_WIDTH);
    reject(json, "Gate matrix too large");
    var typed = json(new SmallModel(TENHOU_3P, SmallModel.V3).header());
    typed.getAsJsonObject("shape").getAsJsonObject("typed").addProperty("context", 1 << 30);
    reject(typed, "context");
  }

  @Test
  public void theFingerprintMustMatchTheInputGeneration() {
    var json = json(new SmallModel(TENHOU_4P, SmallModel.v4(1)).header());
    json.addProperty("inputSchema", SmallModel.V2.format(TENHOU_4P).fingerprint());
    reject(json, "unknown input schema");
  }

  @Test
  public void theRewardMustHaveOneEntryPerSeatOfTheIdentifiedVariant() {
    var json = json(new SmallModel(TENHOU_4P, SmallModel.V2).header());
    json.addProperty("inputSchema", SmallModel.V2.format(TENHOU_3P).fingerprint());
    reject(json, "reward lists 4 ranks, TENHOU_3P has 3");
  }

  private static JsonObject json(ModelHeader header) {
    return JSON.toJsonTree(header.json()).getAsJsonObject();
  }

  private static ModelHeader read(JsonObject json) throws IOException {
    Path directory = Files.createTempDirectory("prism-header");
    try {
      Files.writeString(directory.resolve("model.json"), json.toString());
      return ModelHeader.read(directory);
    } finally {
      DurableFiles.delete(directory);
    }
  }

  private static void reject(JsonObject json, String message) {
    var failure = expectThrows(IOException.class, () -> read(json));
    assertTrue(failure.getMessage().contains(message), failure.getMessage());
  }
}
