package com.epsilon.prism.model;

import static com.epsilon.prism.input.InputSchema.FOUR_PLAYER;

import ai.djl.Device;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.training.ParameterStore;
import com.epsilon.agent.runtime.PinnedUploads;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.mahjong.rules.RankUtility;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.backend.HipFixtures;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.InputSchema.TileField;
import com.epsilon.prism.kernel.EncoderLayerShape;
import com.epsilon.prism.kernel.FeedForwardShape;
import com.epsilon.prism.kernel.LayerRole;
import com.epsilon.prism.run.Snapshot;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Arrays;
import org.testng.Assert;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** 保存したネットワークの model.json のフィンガープリントと、読むときに重みの形を照合することを確かめる。 */
public class PrismNetworkFormatTest {

  private static PrismNetwork network(PrismShape shape, NDManager manager) {
    PrismNetwork network = new PrismNetwork(FOUR_PLAYER, shape);
    network.initialize(manager);
    return network;
  }

  @Test
  public void savedModelCarriesTheOldFingerprints() throws IOException {
    Path root = Files.createTempDirectory("prism-format");
    try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
      Path directory = root.resolve("model");
      PrismShape shape = Batches.small(2);
      network(shape, manager).save(directory);
      JsonObject json =
          JsonParser.parseString(Files.readString(directory.resolve("model.json")))
              .getAsJsonObject();
      Assert.assertEquals(json.get("architecture").getAsString(), PrismArchitecture.V2.id());
      Assert.assertEquals(json.get("inputSchema").getAsString(), "eeeb4f583cd2b92a");
      Assert.assertEquals(json.get("headSchema").getAsString(), "391be70aa4a7bf7b");
      Assert.assertEquals(
          json.getAsJsonObject("shape").toString(),
          "{\"hidden\":64,\"ffn\":128,\"gate\":64,\"depth\":2}");
      Assert.assertEquals(PrismNetwork.readShape(directory), shape);
      Assert.assertEquals(PrismNetwork.load(directory, manager).shape(), shape);
      Assert.assertThrows(
          FileAlreadyExistsException.class, () -> network(shape, manager).save(root));
    } finally {
      Snapshot.deleteTree(root);
    }
  }

  /**
   * 報酬つきで保存すると model.json の最後に reward を書き、読むと同じ報酬が返る。報酬なしの保存は reward を書かず、読むと null が返る。
   */
  @Test
  public void rewardRoundTripsAndIsOmittedWhenAbsent() throws IOException {
    Path root = Files.createTempDirectory("prism-reward");
    try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
      PrismShape shape = Batches.small(2);
      Path plain = root.resolve("plain");
      Path rewarded = root.resolve("rewarded");
      RankReward reward = RankUtility.TENHOU.reward(Variant.TENHOU_4P);
      network(shape, manager).save(plain);
      network(shape, manager).save(rewarded, reward);
      String header = Files.readString(plain.resolve("model.json"));
      Assert.assertFalse(header.contains("reward"), header);
      Assert.assertTrue(header.endsWith("\n}"), header);
      Assert.assertEquals(
          Files.readString(rewarded.resolve("model.json")),
          header.substring(0, header.length() - 2)
              + ",\n"
              + "  \"reward\": {\n"
              + "    \"unit\": \"TENHOU_PT\",\n"
              + "    \"scale\": 135.0,\n"
              + "    \"ranks\": [\n"
              + "      90.0,\n"
              + "      45.0,\n"
              + "      0.0,\n"
              + "      -135.0\n"
              + "    ]\n"
              + "  }\n"
              + "}");
      Assert.assertNull(PrismNetwork.readHeader(plain).reward());
      Assert.assertEquals(PrismNetwork.readHeader(rewarded).reward(), reward);
      Assert.assertEquals(PrismNetwork.load(rewarded, manager).shape(), shape);
    } finally {
      Snapshot.deleteTree(root);
    }
  }

  /** 席の数の違う報酬は保存できない。書いてある報酬が約束を外れるか、席の数が違う model.json は読まない。 */
  @Test
  public void rewardMustFitTheVariantAndTheContract() throws IOException {
    Path root = Files.createTempDirectory("prism-reward");
    try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
      PrismNetwork network = network(Batches.small(2), manager);
      Path refused = root.resolve("refused");
      Assert.assertThrows(
          IllegalArgumentException.class,
          () -> network.save(refused, RankUtility.TENHOU.reward(Variant.TENHOU_3P)));
      Assert.assertFalse(Files.exists(refused));

      String[][] broken = {
        {"\"TENHOU_PT\"", "\"YEN\""},
        {"\"scale\": 135.0", "\"scale\": 0.0"},
        {"\"scale\": 135.0", "\"scale\": 90.0"},
        {"      90.0,\n      45.0,", "      45.0,\n      90.0,"},
        {"      45.0,\n", ""},
      };
      for (int index = 0; index < broken.length; index++) {
        Path directory = root.resolve("broken" + index);
        network.save(directory, RankUtility.TENHOU.reward(Variant.TENHOU_4P));
        PrismNetwork.readHeader(directory);
        replace(directory, broken[index][0], broken[index][1]);
        Assert.assertThrows(
            broken[index][1], IOException.class, () -> PrismNetwork.readHeader(directory));
      }
    } finally {
      Snapshot.deleteTree(root);
    }
  }

  @Test
  public void boardInputsRoundTripAndRejectAnotherFingerprint() throws IOException {
    Path root = Files.createTempDirectory("prism-v4-schema");
    try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
      var shape = new PrismShape.V4();
      Path directory = root.resolve("V4");
      PrismNetwork net = network(shape, manager);
      net.save(directory);
      var loaded = PrismNetwork.load(directory, manager);
      Assert.assertEquals(loaded.shape(), shape);
      Assert.assertSame(loaded.format(), net.format());
      String fingerprint = net.format().fingerprint();
      Assert.assertNotEquals(fingerprint, FOUR_PLAYER.fingerprint());
      replace(directory, fingerprint, FOUR_PLAYER.fingerprint());
      Assert.assertThrows(IOException.class, () -> PrismNetwork.readHeader(directory));
    } finally {
      Snapshot.deleteTree(root);
    }
  }

  /**
   * V4 は隠れ状態の幅・深さ・FFN の幅を全て書き、書いた値の形に読む。どれかが欠けた形は読まず、大きさの違う形は既定の形の重みを読まない。
   */
  @Test
  public void v4WritesEverySize() throws IOException {
    Path root = Files.createTempDirectory("prism-sizes");
    try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
      PrismShape shape = new PrismShape.V4();
      PrismShape candidate =
          new PrismShape.V4(
              PrismShape.V4.HIDDEN, PrismShape.DEFAULT_DEPTH, PrismShape.V4.FFN, 1024);
      PrismShape deep = new PrismShape.V4(384, 3, 1536, 1536);
      Assert.assertEquals(shape, new PrismShape.V4(256, 2, 1536, 1536));
      Assert.assertEquals(shape, ShapeArm.V4.shape());
      for (EncoderLayerShape layer : shape.layers()) {
        Assert.assertEquals(layer.ffn(), new FeedForwardShape.Shared(1536));
      }
      Assert.assertEquals(shape.candidateFfn(), 1536);
      Assert.assertEquals(candidate.ffn(), PrismShape.V4.FFN);
      Assert.assertEquals(candidate.candidateFfn(), 1024);
      Assert.assertEquals(deep.hidden(), 384);
      Assert.assertEquals(deep.gate(), 384);
      Assert.assertEquals(deep.heads(), 12);
      Assert.assertEquals(deep.layers().size(), 3);
      Assert.assertEquals(deep.layers().get(0).role(), LayerRole.ALL_TOKENS);
      Assert.assertEquals(deep.layers().get(1).role(), LayerRole.FIXED_TOKENS);
      Assert.assertEquals(deep.layers().get(2).role(), LayerRole.FIXED_TOKENS);
      Assert.assertThrows(
          IllegalArgumentException.class,
          () -> new PrismShape.V4(256, 4, PrismShape.V4.FFN, PrismShape.V4.FFN));
      Assert.assertThrows(
          IllegalArgumentException.class,
          () -> new PrismShape.V4(288, 2, PrismShape.V4.FFN, PrismShape.V4.FFN));

      network(shape, manager).save(root.resolve("v4"));
      network(candidate, manager).save(root.resolve("candidate"));
      network(deep, manager).save(root.resolve("deep"));
      Assert.assertEquals(
          shapeJson(root.resolve("v4")).toString(),
          "{\"hidden\":256,\"depth\":2,\"ffn\":1536,\"candidate\":1536}");
      Assert.assertEquals(
          shapeJson(root.resolve("candidate")).toString(),
          "{\"hidden\":256,\"depth\":2,\"ffn\":1536,\"candidate\":1024}");
      Assert.assertEquals(
          shapeJson(root.resolve("deep")).toString(),
          "{\"hidden\":384,\"depth\":3,\"ffn\":1536,\"candidate\":1536}");
      Assert.assertEquals(PrismNetwork.load(root.resolve("v4"), manager).shape(), shape);
      Assert.assertEquals(PrismNetwork.readShape(root.resolve("candidate")), candidate);
      Assert.assertEquals(PrismNetwork.load(root.resolve("deep"), manager).shape(), deep);

      Files.copy(
          root.resolve("v4").resolve("weights.bin"),
          root.resolve("candidate").resolve("weights.bin"),
          StandardCopyOption.REPLACE_EXISTING);
      Assert.assertThrows(
          IOException.class, () -> PrismNetwork.load(root.resolve("candidate"), manager));

      Path metadata = root.resolve("v4").resolve("model.json");
      JsonObject header = JsonParser.parseString(Files.readString(metadata)).getAsJsonObject();
      header.getAsJsonObject("shape").remove("candidate");
      Files.writeString(metadata, header.toString());
      Assert.assertThrows(IOException.class, () -> PrismNetwork.readShape(root.resolve("v4")));
    } finally {
      Snapshot.deleteTree(root);
    }
  }

  /** 段階のフィールドは埋め込まず、値を刻みで割った数値として、2 値のフィールドと同じ所に並ぶ（FP32 と BF16）。 */
  @Test
  public void levelFieldsArePackedAsScaledNumbers() {
    try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
      InputFormat format = new PrismShape.V4().inputFormat(FOUR_PLAYER);
      FieldPack pack = TokenType.TILE.pack(format);
      var layout = format.tile();
      int width = layout.width();
      int hit = layout.column(TileField.DISCARD_HIT_WITHIN, 1);
      int live = layout.column(TileField.DISCARD_LIVE_WAITS);
      int tenpai = layout.column(TileField.DISCARD_TENPAI);
      byte[] category = new byte[3 * width];
      category[width + hit] = (byte) 128;
      category[width + live] = 52;
      category[width + tenpai] = 1;
      category[2 * width + hit] = 37;
      category[2 * width + live] = 5;
      int dimension = TokenType.TILE.dimension();
      int embedded = pack.embeddedColumns().length * dimension;
      int inputs = pack.inputWidth(dimension, 0);
      float[] expected = new float[3 * inputs];
      expected[inputs + embedded + Arrays.binarySearch(pack.flagColumns(), hit)] = 1f;
      expected[inputs + embedded + Arrays.binarySearch(pack.flagColumns(), live)] = 52 / 16f;
      expected[inputs + embedded + Arrays.binarySearch(pack.flagColumns(), tenpai)] = 1f;
      expected[2 * inputs + embedded + Arrays.binarySearch(pack.flagColumns(), hit)] = 37 / 128f;
      expected[2 * inputs + embedded + Arrays.binarySearch(pack.flagColumns(), live)] = 5 / 16f;
      FieldPack.Columns columns =
          new FieldPack.Columns(
              manager.create(pack.embeddedColumns()),
              manager.create(pack.namespaceOffsets(), new Shape(1, pack.namespaceOffsets().length)),
              manager.create(pack.flagColumns()),
              manager.create(pack.flagScales()));
      NDArray values =
          manager.create(ByteBuffer.wrap(category), new Shape(3, width), DataType.UINT8);
      for (DataType type : new DataType[] {DataType.FLOAT32, DataType.BFLOAT16}) {
        NDArray table = manager.zeros(new Shape(pack.tableRows(), dimension)).toType(type, false);
        NDArray packed = pack.pack(values, columns, table);
        Assert.assertEquals(packed.getDataType(), type);
        Assert.assertEquals(
            packed.toType(DataType.FLOAT32, false).toFloatArray(), expected, type.toString());
      }
    }
  }

  @Test
  public void typedShapeIsSavedAsV3AndReadUnderEitherName() throws IOException {
    Path root = Files.createTempDirectory("prism-format");
    try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
      PrismShape.V2 small = Batches.small(2);
      PrismShape typed =
          new PrismShape.V3(small.hidden(), small.ffn(), small.gate(), 128, 128, 128, true);
      Path directory = root.resolve("typed");
      network(typed, manager).save(directory);
      Assert.assertEquals(architecture(directory), PrismArchitecture.V3.id());
      Assert.assertEquals(
          shapeJson(directory).toString(),
          "{\"hidden\":64,\"ffn\":128,\"gate\":64,\"depth\":3,"
              + "\"typed\":{\"tile\":128,\"context\":128,\"candidate\":128,\"reread\":true}}");
      Assert.assertEquals(PrismNetwork.load(directory, manager).shape(), typed);
      rename(directory, PrismArchitecture.V3.id(), PrismArchitecture.V2.id());
      Assert.assertEquals(PrismNetwork.load(directory, manager).shape(), typed);
      replace(directory, "\"depth\": 3", "\"depth\": 2");
      IOException shallow =
          Assert.expectThrows(IOException.class, () -> PrismNetwork.readShape(directory));
      Assert.assertTrue(
          shallow.getMessage().contains("typed FFNs need depth 3"), shallow.getMessage());

      Path untyped = root.resolve("untyped");
      network(small, manager).save(untyped);
      Assert.assertEquals(architecture(untyped), PrismArchitecture.V2.id());
      rename(untyped, PrismArchitecture.V2.id(), PrismArchitecture.V3.id());
      IOException thrown =
          Assert.expectThrows(IOException.class, () -> PrismNetwork.readShape(untyped));
      Assert.assertTrue(thrown.getMessage().contains("needs typed FFNs"), thrown.getMessage());
      rename(untyped, PrismArchitecture.V3.id(), "epsilon-prism-v9");
      thrown = Assert.expectThrows(IOException.class, () -> PrismNetwork.readShape(untyped));
      Assert.assertTrue(
          thrown.getMessage().contains("unknown PRISM architecture"), thrown.getMessage());
    } finally {
      Snapshot.deleteTree(root);
    }
  }

  @DataProvider
  public Object[][] invalidV4Fields() {
    return new Object[][] {
      {"eventMode", "true"},
      {"eventMode", "null"},
      {"eventMode", "\"UNKNOWN\""},
      {"reread", "null"},
      {"reread", "1"},
      {"waitRelation", "null"},
      {"waitRelation", "1"},
      {"layer0Ffn", "384.5"},
      {"eventMlpWidth", "0"},
      {"seatBias", "true"},
      {"frontier", "false"},
      {"relationKeys", "false"},
      {"requiredFacts", "null"},
      {"requiredFacts", "[12]"},
      {"requiredFacts", "[\"UNKNOWN\"]"},
      {"requiredFacts", "[\"TEDASHI\",\"TEDASHI\"]"},
      {"ffn", "100"},
      {"ffn", "true"},
      {"candidate", "1536.5"},
      {"candidate", "\"1536\""}
    };
  }

  @Test(dataProvider = "invalidV4Fields")
  public void v4RejectsInvalidShapeFields(String field, String json) throws IOException {
    Path root = Files.createTempDirectory("prism-format");
    try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
      Path directory = root.resolve("model");
      network(new PrismShape.V4(), manager).save(directory);
      Path metadata = directory.resolve("model.json");
      JsonObject header = JsonParser.parseString(Files.readString(metadata)).getAsJsonObject();
      header.getAsJsonObject("shape").add(field, JsonParser.parseString(json));
      Files.writeString(metadata, header.toString());
      Assert.assertThrows(IOException.class, () -> PrismNetwork.readShape(directory));
    } finally {
      Snapshot.deleteTree(root);
    }
  }

  @Test
  public void architectureFollowsTheShape() {
    Assert.assertEquals(PrismShape.standard(3).architecture(), PrismArchitecture.V2);
    Assert.assertEquals(ShapeArm.V3.shape(ShapeArm.V3_DEPTH).architecture(), PrismArchitecture.V3);
    for (PrismArchitecture architecture : PrismArchitecture.values()) {
      Assert.assertEquals(PrismArchitecture.byId(architecture.id()), architecture);
    }
    IllegalArgumentException thrown =
        Assert.expectThrows(
            IllegalArgumentException.class, () -> PrismArchitecture.byId("epsilon-prism-v9"));
    Assert.assertTrue(
        thrown.getMessage().contains("unknown PRISM architecture"), thrown.getMessage());
  }

  private static String architecture(Path directory) throws IOException {
    return JsonParser.parseString(Files.readString(directory.resolve("model.json")))
        .getAsJsonObject()
        .get("architecture")
        .getAsString();
  }

  private static JsonObject shapeJson(Path directory) throws IOException {
    return JsonParser.parseString(Files.readString(directory.resolve("model.json")))
        .getAsJsonObject()
        .getAsJsonObject("shape");
  }

  private static void rename(Path directory, String from, String to) throws IOException {
    replace(directory, '"' + from + '"', '"' + to + '"');
  }

  private static void replace(Path directory, String from, String to) throws IOException {
    Path json = directory.resolve("model.json");
    String text = Files.readString(json);
    Assert.assertTrue(text.contains(from), from);
    Files.writeString(json, text.replace(from, to));
  }

  @Test(dataProvider = "savedShapes", dataProviderClass = ModelShapes.class)
  public void roundTripPreservesShapeAndScores(PrismShape shape) throws IOException {
    Path root = Files.createTempDirectory("prism-format");
    try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
      PrismNetwork network = network(shape, manager);
      Batches.perturb(network, 0.05f, 83);
      var host = HipFixtures.encode(HipFixtures.mixedRows(4, 89), shape);
      Path directory = root.resolve("model");
      network.save(directory);
      Assert.assertEquals(PrismNetwork.readShape(directory), shape);
      Assert.assertEquals(architecture(directory), shape.architecture().id());
      PrismNetwork loaded = PrismNetwork.load(directory, manager);
      ParameterStore store = new ParameterStore(manager, false);
      NetworkInputs inputs = NetworkInputs.of(manager, PinnedUploads.on(manager), host);
      for (Precision precision : Precision.values()) {
        Pass pass = Pass.inference(precision);
        Assert.assertEquals(
            loaded.forward(store, inputs, pass).scores().toByteBuffer(),
            network.forward(store, inputs, pass).scores().toByteBuffer(),
            precision.name());
      }
      for (String key : loaded.inferenceParameters().keys()) {
        Assert.assertFalse(key.contains("reading_") || key.contains("outcome_"));
      }
      replace(directory, network.format().fingerprint(), "0000000000000000");
      Assert.assertThrows(IOException.class, () -> PrismNetwork.readShape(directory));
    } finally {
      Snapshot.deleteTree(root);
    }
  }

  @Test(dataProvider = "savedShapes", dataProviderClass = ModelShapes.class)
  public void loadRejectsWeightsOfAnotherShape(PrismShape built) throws IOException {
    Path root = Files.createTempDirectory("prism-format");
    try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
      PrismShape other =
          switch (built) {
            case PrismShape.V2 v2 ->
                new PrismShape.V2(v2.hidden(), 2 * v2.ffn(), v2.gate(), v2.depth());
            case PrismShape.V3 v3 ->
                new PrismShape.V3(
                    v3.hidden(),
                    v3.ffn(),
                    v3.gate(),
                    2 * v3.tile(),
                    v3.context(),
                    v3.candidate(),
                    v3.reread());
            case PrismShape.V4 v4 -> PrismShape.standard();
          };
      Path directory = root.resolve("built");
      Path wrong = root.resolve("other");
      network(built, manager).save(directory);
      network(other, manager).save(wrong);
      Files.copy(
          wrong.resolve("weights.bin"),
          directory.resolve("weights.bin"),
          StandardCopyOption.REPLACE_EXISTING);
      Assert.assertEquals(PrismNetwork.readShape(directory), built);
      IOException thrown =
          Assert.expectThrows(IOException.class, () -> PrismNetwork.load(directory, manager));
      Assert.assertTrue(
          thrown.getMessage().contains(built instanceof PrismShape.V4 ? "weights" : "shape"),
          thrown.getMessage());
    } finally {
      Snapshot.deleteTree(root);
    }
  }
}
