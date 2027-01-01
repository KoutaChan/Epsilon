package com.epsilon.grp;

import com.epsilon.base.io.AtomicFiles;
import com.epsilon.mahjong.rules.Variant;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.EnumSet;
import java.util.Map;
import java.util.Set;

/**
 * GRP のチェックポイント。1 つのディレクトリに grp.json と weights.f32（float32、リトルエンディアン）を置く。grp.json には
 * モデルの種類・ルール・フィールドの名前と幅・隠れ層の幅・段階ごとの出力ヘッドを持つかを書き、weights.f32 には重みを GrpTensor の宣言の順に
 * 並べる。最適化の状態は持たない。読むときはフィールドの幅を今のコードの幅と比べ、違えば読まない。
 */
public final class GrpCheckpoint {

  public static final String JSON_FILE = "grp.json";
  public static final String WEIGHTS_FILE = "weights.f32";

  /** grp.json に書くモデルの種類の名前。 */
  private static final String NETWORK = "GrpNetwork";

  private static final String MODEL = "model";
  private static final String VARIANT = "variant";
  private static final String FIELDS = "fields";
  private static final String HIDDEN = "hidden";
  private static final String PHASE_HEADS = "phaseHeads";

  private static final Set<String> KEYS = Set.of(MODEL, VARIANT, FIELDS, HIDDEN, PHASE_HEADS);

  private GrpCheckpoint() {}

  /**
   * grp.json と weights.f32 を書く。2 つのファイルは、書き先と同じ親にある一時ディレクトリに書いてから、ディレクトリごとリネーム
   * する。途中で落ちても、半端なチェックポイントは残らない。チェックポイントは上書きしないので、書き先が既にあれば IOException を
   * 投げる。
   *
   * @param directory 書き先のディレクトリ。まだ無いこと
   */
  public static void write(GrpNetwork network, Path directory) throws IOException {
    Path target = directory.toAbsolutePath();
    if (Files.exists(target)) {
      throw new FileAlreadyExistsException(target + " already holds a checkpoint");
    }
    AtomicFiles.createDirectories(target.getParent());
    Path staging = Files.createTempDirectory(target.getParent(), "." + target.getFileName() + ".");
    try {
      AtomicFiles.syncFile(
          Files.writeString(staging.resolve(JSON_FILE), describe(network.shape())));
      AtomicFiles.syncFile(Files.write(staging.resolve(WEIGHTS_FILE), floats(network.weights())));
      AtomicFiles.syncDirectory(staging);
      Files.move(staging, target, StandardCopyOption.ATOMIC_MOVE);
      AtomicFiles.syncDirectory(target.getParent());
    } finally {
      deleteStaging(staging);
    }
  }

  /** ネットワークを読む。読めないとき、grp.json か weights.f32 が今のコードの形に合わないときは IOException を投げる。 */
  public static GrpNetwork read(Path directory) throws IOException {
    JsonObject root = parse(directory);
    String model = string(root, MODEL, directory);
    if (!model.equals(NETWORK)) {
      throw new IOException("Unknown GRP model " + model + " in " + directory);
    }
    if (!root.keySet().equals(KEYS)) {
      throw new IOException(
          JSON_FILE + " in " + directory + " has keys " + root.keySet() + ", expected " + KEYS);
    }
    GrpShape shape = shape(root, directory);
    float[] weights = weights(directory, GrpTensor.starts(shape)[GrpTensor.values().length]);
    try {
      return GrpNetwork.of(shape, weights);
    } catch (IllegalArgumentException invalid) {
      throw new IOException(
          "Invalid weights in " + directory + ": " + invalid.getMessage(), invalid);
    }
  }

  /** weights.f32 から、形で決まる数の値を読む。ファイルの大きさが合わなければ IOException を投げる。 */
  private static float[] weights(Path directory, int count) throws IOException {
    byte[] bytes = Files.readAllBytes(directory.resolve(WEIGHTS_FILE));
    if (bytes.length != Float.BYTES * count) {
      throw new IOException(
          WEIGHTS_FILE
              + " in "
              + directory
              + " has "
              + bytes.length
              + " bytes, the shape needs "
              + Float.BYTES * count);
    }
    float[] weights = new float[count];
    ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(weights);
    return weights;
  }

  /** この書き込みが確保した一時ディレクトリを片付ける。 */
  private static void deleteStaging(Path staging) throws IOException {
    Files.deleteIfExists(staging.resolve(JSON_FILE));
    Files.deleteIfExists(staging.resolve(WEIGHTS_FILE));
    Files.deleteIfExists(staging);
  }

  private static String describe(GrpShape shape) {
    JsonObject fields = new JsonObject();
    for (GrpField field : shape.fields()) {
      fields.addProperty(field.name(), field.width(shape.variant()));
    }
    JsonObject root = new JsonObject();
    root.addProperty(MODEL, NETWORK);
    root.addProperty(VARIANT, shape.variant().name());
    root.add(FIELDS, fields);
    root.addProperty(HIDDEN, shape.hidden());
    root.addProperty(PHASE_HEADS, shape.phaseHeads());
    return new GsonBuilder().setPrettyPrinting().create().toJson(root) + "\n";
  }

  private static byte[] floats(float[] values) {
    ByteBuffer buffer =
        ByteBuffer.allocate(Float.BYTES * values.length).order(ByteOrder.LITTLE_ENDIAN);
    buffer.asFloatBuffer().put(values);
    return buffer.array();
  }

  private static JsonObject parse(Path directory) throws IOException {
    String text = Files.readString(directory.resolve(JSON_FILE), StandardCharsets.UTF_8);
    try {
      return JsonParser.parseString(text).getAsJsonObject();
    } catch (RuntimeException malformed) {
      throw new IOException("Malformed " + JSON_FILE + " in " + directory, malformed);
    }
  }

  private static GrpShape shape(JsonObject root, Path directory) throws IOException {
    try {
      Variant variant = Variant.valueOf(string(root, VARIANT, directory));
      return new GrpShape(
          variant,
          fields(root, variant, directory),
          root.get(HIDDEN).getAsInt(),
          root.get(PHASE_HEADS).getAsBoolean());
    } catch (RuntimeException malformed) {
      throw new IOException(
          "Malformed " + JSON_FILE + " in " + directory + ": " + malformed.getMessage(), malformed);
    }
  }

  /** grp.json に書かれたフィールドを読む。幅が今のコードの幅と違えば IOException を投げる。 */
  private static Set<GrpField> fields(JsonObject root, Variant variant, Path directory)
      throws IOException {
    Set<GrpField> fields = EnumSet.noneOf(GrpField.class);
    for (Map.Entry<String, JsonElement> entry : root.getAsJsonObject(FIELDS).entrySet()) {
      GrpField field = GrpField.valueOf(entry.getKey());
      int width = entry.getValue().getAsInt();
      if (width != field.width(variant)) {
        throw new IOException(
            field
                + " is "
                + width
                + " wide in "
                + directory
                + " but "
                + field.width(variant)
                + " in this code");
      }
      fields.add(field);
    }
    return fields;
  }

  private static String string(JsonObject root, String key, Path directory) throws IOException {
    JsonElement value = root.get(key);
    if (value == null || !value.isJsonPrimitive() || !value.getAsJsonPrimitive().isString()) {
      throw new IOException(JSON_FILE + " in " + directory + " lacks the string " + key);
    }
    return value.getAsString();
  }
}
