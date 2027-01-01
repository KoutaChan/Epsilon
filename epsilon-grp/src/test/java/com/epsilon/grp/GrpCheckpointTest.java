package com.epsilon.grp;

import com.epsilon.mahjong.rules.Variant;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Comparator;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;
import java.util.stream.Stream;
import org.testng.Assert;
import org.testng.annotations.AfterMethod;
import org.testng.annotations.BeforeMethod;
import org.testng.annotations.Test;

/**
 * チェックポイントを確かめる。確かめるのは、書いて読み戻せること、書き換えを拒むこと、ほかの書きかけに触らないこと、grp.json の
 * 中身、形に合わないファイルを拒むこと。
 */
public class GrpCheckpointTest {

  private Path root;

  @BeforeMethod
  public void createRoot() throws IOException {
    root = Files.createTempDirectory("grp-checkpoint");
  }

  @AfterMethod(alwaysRun = true)
  public void deleteRoot() throws IOException {
    try (Stream<Path> paths = Files.walk(root)) {
      for (Path path : paths.sorted(Comparator.reverseOrder()).toList()) {
        Files.delete(path);
      }
    }
  }

  @Test
  public void checkpointsRoundTrip() throws IOException {
    GrpShape shape = new GrpShape(Variant.TENHOU_4P, EnumSet.allOf(GrpField.class), 12, true);
    GrpNetwork network = GrpFixtures.network(shape, 21, 0.5);
    Path directory = root.resolve("model");
    GrpCheckpoint.write(network, directory);
    Assert.assertThrows(
        IOException.class,
        () -> GrpCheckpoint.write(GrpFixtures.network(shape, 22, 0.5), directory));

    GrpNetwork read = GrpCheckpoint.read(directory);
    Assert.assertEquals(read.shape(), shape);
    Assert.assertEquals(read.weights(), network.weights());

    byte[] weights = Files.readAllBytes(directory.resolve(GrpCheckpoint.WEIGHTS_FILE));
    float[] expected = network.weights();
    Assert.assertEquals(weights.length, Float.BYTES * expected.length);
    ByteBuffer buffer = ByteBuffer.wrap(weights).order(ByteOrder.LITTLE_ENDIAN);
    for (float weight : expected) {
      Assert.assertEquals(
          Float.floatToRawIntBits(buffer.getFloat()), Float.floatToRawIntBits(weight));
    }
  }

  /** 別の書き込みが使っているディレクトリとその中身を保つ。 */
  @Test
  public void anotherWritersDirectoryIsPreserved() throws IOException {
    GrpShape shape = GrpFixtures.shape(Variant.TENHOU_4P, 6, false);
    Path directory = root.resolve("model");
    Path staging = root.resolve(".model.writing");
    Files.createDirectories(staging);
    Files.writeString(staging.resolve(GrpCheckpoint.JSON_FILE), "{");
    GrpCheckpoint.write(GrpFixtures.network(shape, 5, 1.0), directory);
    Assert.assertEquals(Files.readString(staging.resolve(GrpCheckpoint.JSON_FILE)), "{");
    Assert.assertEquals(GrpCheckpoint.read(directory).shape(), shape);
  }

  @Test
  public void descriptionNamesTheModelAndTheFieldsOnly() throws IOException {
    GrpShape shape = GrpFixtures.shape(Variant.TENHOU_3P, 6, true);
    Path directory = root.resolve("three");
    GrpCheckpoint.write(GrpFixtures.network(shape, 3, 1.0), directory);
    JsonObject description = description(directory);
    Assert.assertEquals(
        description.keySet(), Set.of("model", "variant", "fields", "hidden", "phaseHeads"));
    Assert.assertEquals(description.get("model").getAsString(), "GrpNetwork");
    Assert.assertEquals(description.get("variant").getAsString(), "TENHOU_3P");
    Assert.assertEquals(description.get("hidden").getAsInt(), 6);
    Assert.assertTrue(description.get("phaseHeads").getAsBoolean());
    JsonObject fields = description.getAsJsonObject("fields");
    Assert.assertEquals(
        List.copyOf(fields.keySet()), List.of("ROUND", "HONBA", "KYOTAKU", "SCORE", "RANK", "GAP"));
    Assert.assertEquals(fields.get("ROUND").getAsInt(), 9);
    Assert.assertEquals(fields.get("RANK").getAsInt(), 9);
    Assert.assertEquals(fields.get("GAP").getAsInt(), 3);
  }

  @Test
  public void filesThatDoNotFitTheCodeAreRefused() throws IOException {
    GrpShape shape = GrpFixtures.shape(Variant.TENHOU_4P, 6, false);
    GrpNetwork network = GrpFixtures.network(shape, 4, 1.0);

    Path width = root.resolve("width");
    GrpCheckpoint.write(network, width);
    JsonObject wider = description(width);
    wider.getAsJsonObject("fields").addProperty("ROUND", 13);
    rewrite(width, wider);
    Assert.assertThrows(IOException.class, () -> GrpCheckpoint.read(width));

    Path model = root.resolve("model");
    GrpCheckpoint.write(network, model);
    JsonObject other = description(model);
    other.addProperty("model", "Other");
    rewrite(model, other);
    Assert.assertThrows(IOException.class, () -> GrpCheckpoint.read(model));

    Path extra = root.resolve("extra");
    GrpCheckpoint.write(network, extra);
    JsonObject versioned = description(extra);
    versioned.addProperty("version", 1);
    rewrite(extra, versioned);
    Assert.assertThrows(IOException.class, () -> GrpCheckpoint.read(extra));

    Path truncated = root.resolve("truncated");
    GrpCheckpoint.write(network, truncated);
    Path weights = truncated.resolve(GrpCheckpoint.WEIGHTS_FILE);
    byte[] bytes = Files.readAllBytes(weights);
    Files.write(weights, Arrays.copyOf(bytes, bytes.length - Float.BYTES));
    Assert.assertThrows(IOException.class, () -> GrpCheckpoint.read(truncated));

    Path infinite = root.resolve("infinite");
    GrpCheckpoint.write(network, infinite);
    Path infiniteWeights = infinite.resolve(GrpCheckpoint.WEIGHTS_FILE);
    byte[] infiniteBytes = Files.readAllBytes(infiniteWeights);
    ByteBuffer.wrap(infiniteBytes)
        .order(ByteOrder.LITTLE_ENDIAN)
        .putFloat(0, Float.POSITIVE_INFINITY);
    Files.write(infiniteWeights, infiniteBytes);
    Assert.assertThrows(IOException.class, () -> GrpCheckpoint.read(infinite));
  }

  private static JsonObject description(Path directory) throws IOException {
    String text =
        Files.readString(directory.resolve(GrpCheckpoint.JSON_FILE), StandardCharsets.UTF_8);
    return JsonParser.parseString(text).getAsJsonObject();
  }

  private static void rewrite(Path directory, JsonObject description) throws IOException {
    Files.writeString(
        directory.resolve(GrpCheckpoint.JSON_FILE), description.toString(), StandardCharsets.UTF_8);
  }
}
