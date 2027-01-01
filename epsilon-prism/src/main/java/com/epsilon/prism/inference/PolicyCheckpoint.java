package com.epsilon.prism.inference;

import com.epsilon.agent.app.RunFiles;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.prism.model.PrismShape;
import com.google.gson.Strictness;
import com.google.gson.stream.JsonReader;
import com.google.gson.stream.JsonToken;
import java.io.IOException;
import java.math.BigDecimal;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashSet;

/**
 * 保存した 1 つの方策のディレクトリ。
 *
 * <pre>
 * policy.json      方策のバージョン。最後に書くので、あれば中身がそろっている
 * m0/model.json    モデルの形・入力の形式・学んだ報酬
 * m0/weights.bin   モデルの重み
 * </pre>
 *
 * @param directory 方策のディレクトリ
 */
public record PolicyCheckpoint(Path directory) {

  /** 書き終えた方策だけが持つファイルの名前。 */
  public static final String POLICY = "policy.json";

  private static final String MODEL = "m0";

  /** 半荘が終わる和了の価値を、確定した順位に合わせるか。 */
  public enum AgariMode {
    LEGACY,
    CERTIFIED
  }

  /** policy.json に書く値。 */
  private record Policy(int version) {}

  /** 方策のディレクトリならその方策を、学習の run のディレクトリなら公開した最新の方策を返す。 */
  public static PolicyCheckpoint latest(Path directory) throws IOException {
    if (Files.isRegularFile(directory.resolve(POLICY))) return new PolicyCheckpoint(directory);
    if (!Files.isDirectory(directory.resolve(RunFiles.SNAPSHOTS))) {
      throw new IOException("No policy in " + directory);
    }
    return new PolicyCheckpoint(RunFiles.latestSnapshot(directory, POLICY));
  }

  /** モデルを書き終えた後に、方策の番号を書く。 */
  public void seal(int version) throws IOException {
    if (version < 0) throw new IllegalArgumentException("Negative policy version: " + version);
    DurableFiles.write(directory.resolve(POLICY), new Policy(version));
  }

  /**
   * policy.json を検査し、和了の順序を返す。V2・V3 は指定が無ければ補正せず、V4 は必ず補正する。
   *
   * @throws IOException バージョンが 0 以上の整数でないか、形に合わない指定があるとき
   */
  public AgariMode readAgariMode(PrismShape shape) throws IOException {
    Path file = directory.resolve(POLICY);
    boolean v4 = shape instanceof PrismShape.V4;
    AgariMode mode = v4 ? AgariMode.CERTIFIED : AgariMode.LEGACY;
    try (var reader = new JsonReader(Files.newBufferedReader(file))) {
      reader.setStrictness(Strictness.STRICT);
      reader.beginObject();
      var keys = new HashSet<String>();
      while (reader.hasNext()) {
        String key = reader.nextName();
        if (!keys.add(key)) throw new IOException("Duplicate key " + key);
        switch (key) {
          case "version" -> {
            if (reader.peek() != JsonToken.NUMBER
                || new BigDecimal(reader.nextString()).intValueExact() < 0) {
              throw new IOException("Invalid version");
            }
          }
          case "agariOrder" -> {
            if (v4 || reader.peek() != JsonToken.STRING) {
              throw new IOException("Invalid agariOrder");
            }
            mode = AgariMode.valueOf(reader.nextString());
          }
          default -> reader.skipValue();
        }
      }
      reader.endObject();
      if (!keys.contains("version") || reader.peek() != JsonToken.END_DOCUMENT) {
        throw new IOException("Missing version or trailing data");
      }
      return mode;
    } catch (IOException
        | IllegalStateException
        | IllegalArgumentException
        | ArithmeticException e) {
      throw new IOException("Cannot read " + file + ": " + e.getMessage(), e);
    }
  }

  /** 打つモデルを保存したディレクトリ。 */
  public Path model() {
    return directory.resolve(MODEL);
  }
}
