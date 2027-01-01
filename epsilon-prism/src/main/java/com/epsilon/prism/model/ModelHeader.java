package com.epsilon.prism.model;

import com.epsilon.agent.checkpoint.CheckpointFiles;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.input.InputFormat;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonDeserializer;
import com.google.gson.JsonObject;
import java.io.IOException;
import java.nio.file.Path;

/**
 * 保存したネットワークの model.json。形の名前と成分、入力の形式のフィンガープリント、学んだ順位の報酬を書く。
 *
 * @param format 入力の形式
 * @param shape 形
 * @param reward 学んだ順位の報酬。書いていなければ null。ネットワークの出す価値に scale を掛けると、報酬の単位の値になる
 */
public record ModelHeader(InputFormat format, PrismShape shape, RankReward reward) {

  /** JSON の木から整数を読むとき、小数の切り捨てや上位ビットの欠落で形の検査を通らないようにする。 */
  private static final JsonDeserializer<Integer> DIMENSION =
      (value, type, context) -> {
        if (!value.isJsonPrimitive() || !value.getAsJsonPrimitive().isNumber()) {
          throw new IllegalArgumentException("Expected an integer dimension, got " + value);
        }
        return value.getAsBigDecimal().intValueExact();
      };

  private static final Gson JSON =
      new GsonBuilder().registerTypeAdapter(int.class, DIMENSION).create();
  private static final String V2 = "epsilon-prism-v2";
  private static final String V3 = "epsilon-prism-v3";
  private static final String V4 = "epsilon-prism-v4";

  /** model.json の並び。 */
  private record Json(
      String architecture, String inputSchema, JsonObject shape, RankReward reward) {}

  /**
   * V2 と V3 の形の書き方。
   *
   * @param typed 局と席、牌、候補の層で別々の FFN の幅。V2 では null
   */
  private record ComposedJson(int hidden, int ffn, int gate, int depth, TypedJson typed) {}

  /**
   * @param reread 候補の層の後に、イベントも読み直す段を持つか。V3 は必ず持つ
   */
  private record TypedJson(int tile, int context, int candidate, boolean reread) {}

  /**
   * 報酬の数を確かめる。
   *
   * @throws IllegalArgumentException 報酬の数が、入力の形式のルールの席の数と違うとき
   */
  public ModelHeader {
    if (reward != null) reward.requireSeats(format.variant());
  }

  /** model.json に書く値。 */
  Record json() {
    return switch (shape) {
      case PrismShape.V2 v2 ->
          json(V2, new ComposedJson(v2.hidden(), v2.ffn(), v2.gate(), v2.depth(), null));
      case PrismShape.V3 v3 -> {
        var typed = new TypedJson(v3.tile(), v3.context(), v3.candidate(), true);
        yield json(V3, new ComposedJson(v3.hidden(), v3.ffn(), v3.gate(), v3.depth(), typed));
      }
      case PrismShape.V4 v4 -> json(V4, v4);
    };
  }

  private Json json(String architecture, Record fields) {
    JsonObject saved = JSON.toJsonTree(fields).getAsJsonObject();
    return new Json(architecture, format.fingerprint(), saved, reward);
  }

  /**
   * 保存したネットワークの model.json を読む。
   *
   * @param directory 保存したディレクトリ
   * @throws IOException 読めないとき、または形・入力の形式・報酬がこのプログラムのものと合わないとき
   */
  public static ModelHeader read(Path directory) throws IOException {
    Json saved = CheckpointFiles.readHeader(directory, Json.class);
    if (saved.architecture() == null || saved.shape() == null) {
      throw new IOException("Not a PRISM model: " + directory);
    }
    try {
      PrismShape shape = shape(saved.architecture(), saved.shape());
      return new ModelHeader(format(shape, saved.inputSchema()), shape, saved.reward());
    } catch (RuntimeException invalid) {
      // Gson は record のコンストラクターが拒んだ理由を例外の原因に入れる。
      String reason =
          invalid.getCause() instanceof IllegalArgumentException cause
              ? cause.getMessage()
              : invalid.getMessage();
      throw new IOException("Not a readable PRISM model: " + directory + ": " + reason, invalid);
    }
  }

  /** V3 の形は、V2 の名前で保存したファイルにもある。どちらの形かは typed の有無で決まる。 */
  private static PrismShape shape(String architecture, JsonObject saved) {
    return switch (architecture) {
      case V2, V3 -> composed(JSON.fromJson(saved, ComposedJson.class));
      case V4 -> JSON.fromJson(saved, PrismShape.V4.class);
      default -> throw new IllegalArgumentException("unknown architecture " + architecture);
    };
  }

  private static PrismShape composed(ComposedJson saved) {
    TypedJson typed = saved.typed();
    if (typed == null) {
      return new PrismShape.V2(saved.hidden(), saved.ffn(), saved.gate(), saved.depth());
    }
    if (saved.depth() != PrismShape.V3.DEPTH || !typed.reread()) {
      throw new IllegalArgumentException("unsupported shape " + saved);
    }
    return new PrismShape.V3(
        saved.hidden(),
        saved.ffn(),
        saved.gate(),
        typed.tile(),
        typed.context(),
        typed.candidate());
  }

  /** フィンガープリントの合うルールの、入力の形式を選ぶ。 */
  private static InputFormat format(PrismShape shape, String fingerprint) {
    for (Variant variant : Variant.values()) {
      InputFormat format = shape.format(variant);
      if (format.fingerprint().equals(fingerprint)) return format;
    }
    throw new IllegalArgumentException("unknown input schema " + fingerprint);
  }
}
