package com.epsilon.reviewer.model;

import com.epsilon.agent.policy.ModelFamilies;
import com.epsilon.agent.policy.ModelFamily;
import com.epsilon.agent.policy.Series;
import com.epsilon.agent.settings.Json;
import com.epsilon.agent.settings.Layer;
import com.epsilon.agent.settings.Node;
import com.epsilon.agent.settings.Settings;
import com.epsilon.agent.settings.SettingsException;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * 起動時に models.json から読んだモデルの一覧。ファイルの形は {@link ModelsFile} で、設定ファイルと同じ仕組みで読む。知らないフィールド、
 * 型や範囲の誤り、知らない系列やルール、重複、一覧に無い既定のモデル、1 つのルールに 2 つの既定のモデルがあれば、誤りを全て集めてから
 * 起動を失敗させる。使えるかどうかは、中身のハッシュを作らずに決める。画面に出すカタログは作っておき、使えるかどうかが変わったときだけ
 * 作り直す。チェックポイントの相対パスは、models.json のあるフォルダーを起点にする。
 *
 * <p>モデルが学んだ報酬は、チェックポイントが持っていればそれを、無ければ models.json に書いた報酬を使う。両方にあって違えば、
 * models.json の誤りとして起動を失敗させる。
 */
public final class ModelCatalog {
  private static final Logger LOG = LoggerFactory.getLogger(ModelCatalog.class);

  /** models.json の大きさの上限（バイト）。 */
  private static final int FILE_LIMIT = 1024 * 1024;

  /** models.json の順に並べたモデル。チェックポイントが変わったと分かったら、値を差し替える。 */
  private final Map<ModelKey, ModelEntry> entries;

  private final Map<ModelKey, CheckpointFingerprint> fingerprints;

  /** ルールごとの既定のモデル（models.json の順）。 */
  private final List<ModelKey> defaultModels;

  private volatile CatalogView view;

  private ModelCatalog(
      Map<ModelKey, ModelEntry> entries,
      Map<ModelKey, CheckpointFingerprint> fingerprints,
      List<ModelKey> defaultModels) {
    this.entries = entries;
    this.fingerprints = fingerprints;
    this.defaultModels = List.copyOf(defaultModels);
    view = buildView();
  }

  /**
   * models.json を読む。チェックポイントを読めないモデルと、その系列を扱うクラスがクラスパスに無いモデルは、起動を止めずに使えないモデルとして載せる。
   *
   * @throws SettingsException models.json の形が正しくないとき、または models.json に書いた報酬がチェックポイントの報酬と違うとき
   *     （誤り 1 つを 1 行に書き、キーのパスと書いた場所を添える）
   * @throws IOException models.json が読めないとき
   */
  public static ModelCatalog load(Path modelsJson, ModelFamilies families) throws IOException {
    ModelsFile file = read(modelsJson);
    Path base = modelsJson.toAbsolutePath().getParent();
    Map<ModelKey, ModelEntry> entries = new LinkedHashMap<>();
    Map<ModelKey, CheckpointFingerprint> fingerprints = new HashMap<>();
    List<String> problems = new ArrayList<>();
    for (int index = 0; index < file.models().size(); index++) {
      ModelsFile.Model model = file.models().get(index);
      ModelKey key = model.key();
      Series series = Series.ofId(model.series());
      Path checkpoint =
          model.checkpoint() == null ? null : base.resolve(model.checkpoint()).normalize();
      RankReward reward = model.reward() == null ? null : model.reward().value();
      Optional<ModelFamily> family = family(key, series, families);
      boolean available = family.isPresent();
      if (available && checkpoint != null) {
        Optional<Registered> registered = register(key, series, family.get(), checkpoint);
        available = registered.isPresent();
        if (available) {
          fingerprints.put(key, registered.get().fingerprint());
          RankReward learned = registered.get().reward().orElse(reward);
          if (reward != null && !reward.equals(learned)) {
            problems.add(
                "Invalid setting models["
                    + index
                    + "].reward at "
                    + modelsJson
                    + ": differs from the reward of the checkpoint, "
                    + learned);
          }
          reward = learned;
        }
      }
      entries.put(
          key,
          new ModelEntry(
              key,
              model.displayName(),
              model.version(),
              series,
              checkpoint,
              model.options().policy(),
              model.variant(),
              model.sha256(),
              model.options().temperature(),
              reward,
              available));
    }
    if (!problems.isEmpty()) throw new SettingsException(problems);
    List<ModelKey> defaultModels =
        file.defaultModels().stream().map(ModelsFile.Reference::key).toList();
    return new ModelCatalog(entries, fingerprints, defaultModels);
  }

  /** models.json を、設定ファイルと同じ仕組みで {@link ModelsFile} に読む。 */
  private static ModelsFile read(Path modelsJson) throws IOException {
    if (Files.size(modelsJson) > FILE_LIMIT)
      throw new SettingsException(
          List.of(
              "Model catalog " + modelsJson + " exceeds the limit of " + FILE_LIMIT + " bytes"));
    String origin = modelsJson.toString();
    Node.Table tree = Json.read(Files.readString(modelsJson, StandardCharsets.UTF_8), origin);
    return Settings.bind(
            ModelsFile.class, List.of(new Layer(origin, Layer.Source.FILE, tree, List.of())))
        .value();
  }

  /** 系列を扱うクラスの入口。クラスパスに無ければ警告のログを書いて empty を返す。 */
  private static Optional<ModelFamily> family(ModelKey key, Series series, ModelFamilies families) {
    Optional<ModelFamily> family = families.find(series);
    if (family.isEmpty())
      LOG.warn(
          "Model {} {} has no model family for series {}.",
          key.modelId(),
          key.revision(),
          series.id());
    return family;
  }

  /**
   * 起動時にチェックポイントから読む物。
   *
   * @param reward チェックポイントが持つ、モデルが学んだ報酬。持っていなければ空
   */
  private record Registered(CheckpointFingerprint fingerprint, Optional<RankReward> reward) {}

  /**
   * チェックポイントのフィンガープリントを取り、価値を出す系列ならモデルが学んだ報酬を読む。読めなければ警告のログを書いて empty を返す。
   */
  private static Optional<Registered> register(
      ModelKey key, Series series, ModelFamily family, Path checkpoint) {
    try {
      CheckpointFingerprint fingerprint = CheckpointFingerprint.of(checkpoint);
      Optional<RankReward> reward =
          ModelEntry.valued(series) ? family.reward(checkpoint) : Optional.empty();
      return Optional.of(new Registered(fingerprint, reward));
    } catch (IOException | RuntimeException failure) {
      LOG.warn(
          "Model {} {} has an unreadable checkpoint: {}",
          key.modelId(),
          key.revision(),
          failure.toString());
      return Optional.empty();
    }
  }

  /** models.json を持たないサーバの、空のカタログ。 */
  public static ModelCatalog empty() {
    return new ModelCatalog(new LinkedHashMap<>(), Map.of(), List.of());
  }

  /** 作っておいたカタログを返す（ハッシュは作らない）。 */
  public CatalogView view() {
    return view;
  }

  /** @throws ReviewerException model_unavailable（カタログに無いか、使えないとき） */
  public ModelEntry require(ModelKey key) {
    ModelEntry entry = entry(key);
    if (entry == null || !entry.available())
      throw new ReviewerException(ErrorCode.MODEL_UNAVAILABLE);
    return entry;
  }

  /**
   * モデルの今の revision を返す（models.json で最後に書いた revision）。使えるかどうかは見ない。
   *
   * @return 今の revision を指すキー。カタログにそのモデルが無ければ空
   */
  public synchronized Optional<ModelKey> current(String modelId) {
    ModelKey found = null;
    for (ModelKey key : entries.keySet()) if (key.modelId().equals(modelId)) found = key;
    return Optional.ofNullable(found);
  }

  /**
   * もしもで使うバージョンを選ぶ。解析を作ったバージョンが使えればそれを、使えなければそのモデルの今のバージョンを返す。同じモデルの
   * 複数のバージョンをカタログに並べたとき、古いバージョンの解析へ新しいバージョンで答えないようにするため。
   *
   * @param written 解析を作ったモデルのバージョン
   * @return もしもで使うモデルのキー
   * @throws ReviewerException model_unavailable（カタログにそのモデルが無いとき）
   */
  public ModelKey scenarioModel(ModelKey written) {
    ModelEntry entry = entry(written);
    if (entry != null && entry.available()) return written;
    return current(written.modelId())
        .orElseThrow(() -> new ReviewerException(ErrorCode.MODEL_UNAVAILABLE));
  }

  /** チェックポイントが登録したときと違うと分かったモデルを、以後使えなくする。 */
  void markChanged(ModelKey key) {
    synchronized (this) {
      entries.computeIfPresent(key, (ignored, entry) -> entry.unavailable());
      view = buildView();
    }
    LOG.warn("Model {} {} changed after it was registered.", key.modelId(), key.revision());
  }

  /** 起動時に取ったフィンガープリント。チェックポイントを持ち、使えるモデルにだけある。 */
  CheckpointFingerprint fingerprint(ModelKey key) {
    return fingerprints.get(key);
  }

  /** カタログのモデル。無ければ null。 */
  private synchronized ModelEntry entry(ModelKey key) {
    return entries.get(key);
  }

  private CatalogView buildView() {
    List<CatalogModel> models = new ArrayList<>(entries.size());
    for (ModelEntry entry : entries.values())
      models.add(
          new CatalogModel(
              entry.key().modelId(),
              entry.key().revision(),
              entry.displayName(),
              entry.version(),
              entry.variant().seats(),
              entry.available(),
              entry.reward()));
    return new CatalogView(List.copyOf(models), defaultModels);
  }
}
