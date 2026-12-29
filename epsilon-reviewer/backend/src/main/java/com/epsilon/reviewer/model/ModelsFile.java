package com.epsilon.reviewer.model;

import com.epsilon.agent.policy.Series;
import com.epsilon.agent.settings.Change;
import com.epsilon.agent.settings.InvalidSetting;
import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Presence;
import com.epsilon.mahjong.rules.Variant;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Pattern;

/**
 * models.json の中身。起動時に設定ファイルと同じ仕組みで読み、知らないフィールド、型や範囲の誤りを全て集めてから起動を失敗させる。
 * 同じモデルのバージョンが 2 回出たとき、既定のモデルが一覧に無いとき、1 つのルールに既定のモデルが 2 つあるときも誤りにする。
 *
 * @param models モデルの一覧。画面に出す順
 * @param defaultModels ルールごとの既定のモデル。牌譜を読んだとき、画面はその牌譜の人数のモデルの中からこれを選んでおく。1 つの
 *     ルールに 1 つまで。無ければ空
 */
public record ModelsFile(
    @Key(doc = "モデルの一覧（画面に出す順）", presence = Presence.REQUIRED, change = Change.MACHINE)
        List<Model> models,
    @Key(
            doc = "ルールごとに、牌譜を読んだときに選んでおくモデル（1 つのルールに 1 つまで）",
            presence = Presence.ABSENT,
            change = Change.MACHINE)
        List<Reference> defaultModels) {

  private static final Pattern SHA256 = Pattern.compile("[0-9a-f]{64}");

  public ModelsFile {
    Map<ModelKey, Variant> variants = new HashMap<>();
    for (int index = 0; index < models.size(); index++) {
      Model model = models.get(index);
      if (variants.putIfAbsent(model.key(), model.variant()) != null) {
        throw new InvalidSetting(
            "models",
            "models[" + index + "] repeats the model " + model.modelId() + " " + model.revision());
      }
    }
    defaultModels = defaultModels == null ? List.of() : List.copyOf(defaultModels);
    Set<Variant> ruled = EnumSet.noneOf(Variant.class);
    for (int index = 0; index < defaultModels.size(); index++) {
      Variant variant = variants.get(defaultModels.get(index).key());
      if (variant == null) {
        throw new InvalidSetting(
            "defaultModels", "defaultModels[" + index + "] names no model of the catalog");
      }
      if (!ruled.add(variant)) {
        throw new InvalidSetting(
            "defaultModels",
            "defaultModels[" + index + "] is a second default model for " + variant);
      }
    }
    models = List.copyOf(models);
  }

  /**
   * モデル 1 つ。
   *
   * @param series 系列の名前（{@link Series#id}）
   * @param variant モデルが読む牌譜のルール
   * @param checkpoint チェックポイントのフォルダー（models.json のあるフォルダーからの相対パスか、絶対パス）。チェックポイントを使わない系列は null
   * @param options 方策を開く引数と表示の温度
   * @param sha256 チェックポイントのフォルダーの SHA-256。初めて開くときに、これで中身を確かめる。無ければ null
   * @param reward モデルが学んだ最終順位の報酬。チェックポイントが報酬を持たない、価値を出す系列のモデルに書く。無ければ null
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
      @Key(doc = "方策を開く引数と表示の温度") ModelOptions options,
      @Key(doc = "チェックポイントのフォルダーの SHA-256", presence = Presence.ABSENT) String sha256,
      @Key(doc = "モデルが学んだ最終順位の報酬（チェックポイントが報酬を持たないモデルに書く）", presence = Presence.ABSENT)
          ModelReward reward) {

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
      if ((checkpoint != null) != kind.checkpointed()) {
        throw new InvalidSetting(
            "checkpoint",
            "series "
                + series
                + (kind.checkpointed() ? " needs a checkpoint" : " takes no checkpoint"));
      }
      if (sha256 != null && !SHA256.matcher(sha256).matches()) {
        throw new InvalidSetting("sha256", "expected 64 lowercase hexadecimal digits");
      }
      if (sha256 != null && checkpoint == null) {
        throw new InvalidSetting("sha256", "needs a checkpoint");
      }
      if (reward != null && !ModelEntry.valued(kind)) {
        throw new InvalidSetting(
            "reward", "series " + series + " gives no values, so it takes no reward");
      }
      if (reward != null && reward.ranks().size() != variant.seats()) {
        throw new InvalidSetting(
            "reward.ranks", "expected " + variant.seats() + " ranks for " + variant);
      }
    }

    private static void requireText(String field, String text) {
      if (text.isBlank()) {
        throw new InvalidSetting(field, "must not be blank");
      }
    }

    /** モデルのキー。 */
    ModelKey key() {
      return new ModelKey(modelId, revision);
    }
  }

  /**
   * カタログの中のモデルを指す値。
   *
   * @param revision 重みを見分ける名前
   */
  public record Reference(
      @Key(doc = "モデルの名前", presence = Presence.REQUIRED) String modelId,
      @Key(doc = "重みを見分ける名前", presence = Presence.REQUIRED) String revision) {

    /** モデルのキー。 */
    ModelKey key() {
      return new ModelKey(modelId, revision);
    }
  }
}
