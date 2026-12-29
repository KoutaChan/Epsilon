package com.epsilon.reviewer.model;

import com.epsilon.agent.policy.ModelFamilies;
import com.epsilon.agent.settings.SettingsException;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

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
   * 前に解析したモデルで評価し直すときのバージョンを選ぶ。解析したバージョンが使えればそれを、使えなければ同じモデルの最後に書いたバージョンを返す。
   * 同じモデルのバージョンは、同じ報酬で学んだものとみなす。
   *
   * @throws ReviewerException model_unavailable（同じモデルがカタログに無い）
   */
  public ModelKey successor(ModelKey analysed) {
    RegisteredModel same = models.get(analysed);
    if (same != null && same.available()) return analysed;
    return models.keySet().stream()
        .filter(key -> key.modelId().equals(analysed.modelId()))
        .reduce((earlier, later) -> later)
        .orElseThrow(() -> new ReviewerException(ErrorCode.MODEL_UNAVAILABLE));
  }
}
