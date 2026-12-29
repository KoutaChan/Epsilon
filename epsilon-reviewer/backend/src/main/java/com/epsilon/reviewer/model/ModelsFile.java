package com.epsilon.reviewer.model;

import com.epsilon.agent.policy.PolicyOptions;
import com.epsilon.agent.policy.Series;
import com.epsilon.agent.runtime.Kernels;
import com.epsilon.agent.runtime.NetworkDevices;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.agent.settings.Change;
import com.epsilon.agent.settings.InvalidSetting;
import com.epsilon.agent.settings.Json;
import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Layer;
import com.epsilon.agent.settings.Node;
import com.epsilon.agent.settings.Presence;
import com.epsilon.agent.settings.Range;
import com.epsilon.agent.settings.Settings;
import com.epsilon.agent.settings.SettingsException;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.mahjong.rules.RewardUnit;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.reviewer.document.ModelInfo;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Pattern;

/**
 * models.json の中身。設定ファイルと同じ仕組みで読むので、知らないフィールドや型と範囲の誤りは、全て集めて 1 回で伝える。
 *
 * @param models モデルの一覧。画面に出す順
 * @param defaultModels 牌譜を読んだときに選んでおくモデル。1 つのルールに 1 つまで
 */
public record ModelsFile(
    @Key(doc = "モデルの一覧（画面に出す順）", presence = Presence.REQUIRED, change = Change.MACHINE)
        List<Model> models,
    @Key(
            doc = "牌譜を読んだときに選んでおくモデル（1 つのルールに 1 つまで）",
            presence = Presence.ABSENT,
            change = Change.MACHINE)
        List<ModelKey> defaultModels) {
  /** ファイルの大きさの上限（バイト）。 */
  private static final int LIMIT = 1024 * 1024;

  private static final Pattern SHA256 = Pattern.compile("[0-9a-f]{64}");

  public ModelsFile {
    Map<ModelKey, Variant> variants = new HashMap<>();
    for (int index = 0; index < models.size(); index++) {
      Model model = models.get(index);
      if (variants.putIfAbsent(model.key(), model.variant()) != null)
        throw new InvalidSetting(
            "models", "models[" + index + "] repeats the model " + model.key());
    }
    defaultModels = defaultModels == null ? List.of() : List.copyOf(defaultModels);
    Set<Variant> ruled = EnumSet.noneOf(Variant.class);
    for (int index = 0; index < defaultModels.size(); index++) {
      String name = "defaultModels[" + index + "]";
      Variant variant = variants.get(defaultModels.get(index));
      if (variant == null)
        throw new InvalidSetting("defaultModels", name + " names no model of the catalog");
      if (!ruled.add(variant))
        throw new InvalidSetting(
            "defaultModels", name + " is a second default model for " + variant);
    }
  }

  /** @throws SettingsException 形が正しくない */
  static ModelsFile read(Path file) throws IOException {
    if (Files.size(file) > LIMIT)
      throw new SettingsException(
          List.of("Model catalog " + file + " exceeds the limit of " + LIMIT + " bytes"));
    String origin = file.toString();
    Node.Table tree = Json.read(Files.readString(file, StandardCharsets.UTF_8), origin);
    var layer = new Layer(origin, Layer.Source.FILE, tree, List.of());
    return Settings.bind(ModelsFile.class, List.of(layer)).value();
  }

  /**
   * モデル 1 つ。
   *
   * @param checkpoint models.json のあるフォルダーからの相対パスか、絶対パス。チェックポイントを使わない系列は null
   * @param sha256 チェックポイントのフォルダーの SHA-256。確かめないなら null
   * @param reward モデルが学んだ最終順位の報酬。チェックポイントが持っているか、分からなければ null
   */
  public record Model(
      @Key(doc = "モデルの名前", presence = Presence.REQUIRED) String modelId,
      @Key(doc = "重みを見分ける名前（重みを替えたら変える）", presence = Presence.REQUIRED) String revision,
      @Key(doc = "画面に出す名前", presence = Presence.REQUIRED) String displayName,
      @Key(doc = "画面に出すバージョン", presence = Presence.REQUIRED) String version,
      @Key(doc = "系列（epsilon-prism・epsilon-nano・epsilon・rulebot）", presence = Presence.REQUIRED)
          String series,
      @Key(doc = "モデルが読む牌譜のルール", presence = Presence.REQUIRED) Variant variant,
      @Key(doc = "チェックポイントのフォルダー（models.json のあるフォルダーからの相対パスか、絶対パス）", presence = Presence.ABSENT)
          Path checkpoint,
      @Key(doc = "方策を開く引数と表示の温度") Options options,
      @Key(doc = "チェックポイントのフォルダーの SHA-256", presence = Presence.ABSENT) String sha256,
      @Key(doc = "モデルが学んだ最終順位の報酬（チェックポイントが報酬を持たないモデルに書く）", presence = Presence.ABSENT)
          Reward reward) {
    public Model {
      requireText("modelId", modelId);
      requireText("revision", revision);
      requireText("displayName", displayName);
      requireText("version", version);
      Series kind;
      try {
        kind = Series.ofId(series);
      } catch (IllegalArgumentException unknown) {
        throw new InvalidSetting(
            "series", "expected one of " + Arrays.stream(Series.values()).map(Series::id).toList());
      }
      if ((checkpoint != null) != kind.checkpointed())
        throw new InvalidSetting(
            "checkpoint",
            "series "
                + series
                + (kind.checkpointed() ? " needs a checkpoint" : " takes no checkpoint"));
      if (sha256 != null && !SHA256.matcher(sha256).matches())
        throw new InvalidSetting("sha256", "expected 64 lowercase hexadecimal digits");
      if (sha256 != null && checkpoint == null)
        throw new InvalidSetting("sha256", "needs a checkpoint");
      if (reward != null && !valued(kind))
        throw new InvalidSetting(
            "reward", "series " + series + " gives no values, so it takes no reward");
      if (reward != null && reward.ranks().size() != variant.seats())
        throw new InvalidSetting(
            "reward.ranks", "expected " + variant.seats() + " ranks for " + variant);
    }

    private static void requireText(String field, String text) {
      if (text.isBlank()) throw new InvalidSetting(field, "must not be blank");
    }

    ModelKey key() {
      return new ModelKey(modelId, revision);
    }

    ModelInfo info() {
      return new ModelInfo(modelId, revision, displayName, version);
    }

    /** 手の価値を出すか。 */
    boolean valued() {
      return valued(Series.ofId(series));
    }

    private static boolean valued(Series series) {
      return series == Series.PRISM;
    }
  }

  /**
   * 方策を開く引数（{@link PolicyOptions}）と、価値から表示の確率を作る温度。
   *
   * @param temperature 単位は効用。null なら方策の温度を使う
   */
  public record Options(
      @Key(doc = "推論のデバイス（cpu か gpuN）", value = "cpu") String device,
      @Key(doc = "計算に使う数値の型", value = "FLOAT32") Precision precision,
      @Key(doc = "1 回の推論にまとめる行数の上限", value = "8") @Range(min = 1) int maxBatch,
      @Key(doc = "推論のバックエンド（専用のカーネルを持たない系列では、開くときに断る）", value = "EAGER") Kernels kernels,
      @Key(doc = "価値から表示の確率を作る温度（単位は効用。書かなければ方策の温度を使う）", presence = Presence.ABSENT)
          @Range(min = 0, minInclusive = false)
          Double temperature) {
    public Options {
      try {
        NetworkDevices.device(device);
      } catch (IllegalArgumentException invalid) {
        throw new InvalidSetting("device", "expected cpu or gpuN");
      }
    }

    PolicyOptions policy() {
      return new PolicyOptions(device, precision, maxBatch, kernels);
    }
  }

  /** 最終順位の報酬（{@link RankReward} と同じ形）。 */
  public record Reward(
      @Key(doc = "報酬の単位", presence = Presence.REQUIRED) RewardUnit unit,
      @Key(doc = "モデルの価値 1 が、この単位でいくつに当たるか", presence = Presence.REQUIRED) double scale,
      @Key(doc = "1 位からの順位ごとの報酬（この単位での数）", presence = Presence.REQUIRED) List<Double> ranks) {
    public Reward {
      ranks = new RankReward(unit, scale, ranks).ranks();
    }

    RankReward value() {
      return new RankReward(unit, scale, ranks);
    }
  }
}
