package com.epsilon.reviewer.model;

import com.epsilon.mahjong.rules.RankReward;
import java.util.List;

/**
 * 画面に出すモデルの一覧。
 *
 * @param models models.json の順
 * @param defaultModels ルールごとの既定のモデル
 */
public record CatalogView(List<Model> models, List<ModelKey> defaultModels) {
  /**
   * モデル 1 つ。
   *
   * @param seats モデルが読む牌譜の人数（4 か 3）
   * @param available 使えるか。使えない理由はログにだけ書く
   * @param reward モデルが学んだ最終順位の報酬。分からなければ null
   */
  public record Model(
      String modelId,
      String revision,
      String displayName,
      String version,
      int seats,
      boolean available,
      RankReward reward) {
    static Model of(RegisteredModel model) {
      ModelsFile.Model declared = model.declared();
      return new Model(
          declared.modelId(),
          declared.revision(),
          declared.displayName(),
          declared.version(),
          declared.variant().seats(),
          model.available(),
          model.reward());
    }
  }
}
