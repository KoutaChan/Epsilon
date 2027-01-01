package com.epsilon.reviewer.model;

import com.epsilon.agent.policy.ModelFamilies;
import com.epsilon.agent.settings.SettingsException;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;

/** 起動時に models.json から読んだモデルの一覧。チェックポイントを読めないモデルは、起動を止めずに、使えないモデルとして載せる。 */
public final class ModelCatalog {
  /** models.json の順。 */
  private final Map<ModelKey, RegisteredModel> models = new LinkedHashMap<>();

  private final List<ModelKey> defaultModels;

  private ModelCatalog(List<ModelKey> defaultModels) {
    this.defaultModels = defaultModels;
  }

  /** モデルの無いカタログ。 */
  public static ModelCatalog empty() {
    return new ModelCatalog(List.of());
  }

  /**
   * @throws SettingsException models.json の形が正しくないか、書いた報酬がチェックポイントの報酬と違う
   * @throws IOException models.json を読めない
   */
  public static ModelCatalog load(Path modelsJson, ModelFamilies families) throws IOException {
    ModelsFile file = ModelsFile.read(modelsJson);
    Path base = modelsJson.toAbsolutePath().getParent();
    var catalog = new ModelCatalog(file.defaultModels());
    List<String> problems = new ArrayList<>();
    for (int index = 0; index < file.models().size(); index++) {
      var model = new RegisteredModel(file.models().get(index), base, families);
      if (model.rewardConflicts())
        problems.add(
            "Invalid setting models["
                + index
                + "].reward at "
                + modelsJson
                + ": differs from the reward of the checkpoint, "
                + model.reward());
      catalog.models.put(model.key(), model);
    }
    if (!problems.isEmpty()) throw new SettingsException(problems);
    return catalog;
  }

  public CatalogView view() {
    return new CatalogView(
        models.values().stream().map(CatalogView.Model::of).toList(), defaultModels);
  }

  /** @throws ReviewerException model_unavailable（カタログに無いか、使えない） */
  public void require(ModelKey key) {
    usable(key);
  }

  RegisteredModel usable(ModelKey key) {
    RegisteredModel model = models.get(key);
    if (model == null || !model.available())
      throw new ReviewerException(ErrorCode.MODEL_UNAVAILABLE);
    return model;
  }

  /**
   * 前に解析したモデルで評価し直すときのバージョンを選ぶ。解析したバージョンが使えればそれを返す。使えなければ、同じモデルの使えるバージョンのうち、
   * 解析と同じ報酬で学んだ最後のものを返す。報酬が違うと、評価の損失を、解析の損失と同じ単位に直せない。
   *
   * @param reward 解析したときの報酬を読む。解析したバージョンを使えないときだけ呼ぶ。null を返したら、報酬は比べない
   * @throws ReviewerException model_unavailable（評価し直せるバージョンが無い）と、{@code reward} が投げるもの
   */
  public ModelKey successor(ModelKey analysed, Supplier<RankReward> reward) {
    RegisteredModel same = models.get(analysed);
    if (same != null && same.available()) return analysed;
    RankReward expected = reward.get();
    return models.values().stream()
        .filter(model -> model.key().modelId().equals(analysed.modelId()) && model.available())
        .filter(model -> expected == null || expected.equals(model.reward()))
        .reduce((earlier, later) -> later)
        .map(RegisteredModel::key)
        .orElseThrow(() -> new ReviewerException(ErrorCode.MODEL_UNAVAILABLE));
  }
}
