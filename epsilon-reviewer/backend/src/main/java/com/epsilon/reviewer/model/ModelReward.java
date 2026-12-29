package com.epsilon.reviewer.model;

import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Presence;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.mahjong.rules.RewardUnit;
import java.util.List;

/**
 * models.json に書く、モデルが学んだ最終順位の報酬（{@link RankReward} と同じ形）。チェックポイントが報酬を持たないモデルに書く。
 *
 * @param scale モデルの価値 1 が、この単位でいくつに当たるか
 * @param ranks 1 位からの順位ごとの報酬（この単位での数）
 */
public record ModelReward(
    @Key(doc = "報酬の単位", presence = Presence.REQUIRED) RewardUnit unit,
    @Key(doc = "モデルの価値 1 が、この単位でいくつに当たるか", presence = Presence.REQUIRED) double scale,
    @Key(doc = "1 位からの順位ごとの報酬（この単位での数）", presence = Presence.REQUIRED) List<Double> ranks) {

  public ModelReward {
    ranks = new RankReward(unit, scale, ranks).ranks();
  }

  /** 報酬の値にする。 */
  RankReward value() {
    return new RankReward(unit, scale, ranks);
  }
}
