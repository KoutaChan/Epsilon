package com.epsilon.prism.train.learn;

import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Range;

/**
 * 1 つの比較から求める損失。価値と温度は効用の単位で書く。
 *
 * @param finishUntil {@link #finish(long)} が 0 になる行数。0 なら最後まで使う
 */
public record ObjectiveSettings(
    @Key(doc = "候補の中の期待効用を取る分布の温度（効用の単位）", value = "0.07") @Range(min = 1e-6) double temperature,
    @Key(doc = "候補の平均を引いた価値と効用の、二乗誤差の係数", value = "1.5") @Range(min = 0) double center,
    @Key(doc = "最終順位の分布の交差エントロピーの係数", value = "0.072") @Range(min = 0) double ranks,
    @Key(doc = "候補の間の効用の分散の見積もりの、何乗に反比例する重みを比較に掛けるか", value = "0.25") @Range(min = 0, max = 1)
        double balance,
    @Key(doc = "局の終わり方（和了・放銃・流局の別と点、聴牌と局の終わりまでのおよその巡数）の交差エントロピーの係数", value = "0.067")
        @Range(min = 0)
        double finish,
    @Key(doc = "1 本のネットワークがこの行数を読んだ後は、finish を 0 にする。0 なら最後まで使う", value = "2900000000")
        @Range(min = 0)
        long finishUntil,
    @Key(doc = "学習率を保つ間、finish の勾配のうち幹へ流す割合。終わり方の頭は割合によらず学ぶ", value = "1.0")
        @Range(min = 0, max = 1)
        double finishFlow,
    @Key(doc = "学習率を下げる間、finish の勾配のうち幹へ流す割合", value = "0.0") @Range(min = 0, max = 1)
        double finishFade) {

  /** 1 本のネットワークが rows 行を読んだ時の、終わり方の損失の係数。 */
  public double finish(long rows) {
    return finishUntil > 0 && rows >= finishUntil ? 0 : finish;
  }
}
