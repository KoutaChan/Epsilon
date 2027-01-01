package com.epsilon.prism.train.collect;

import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Range;
import com.epsilon.prism.train.compare.Kind;
import java.util.Arrays;

/** 局面の種類ごとの割合で選ぶ、打ち比べ。鳴きか見送りを選ぶ局面は全ての手を、ほかの局面は代表の数手を打ち比べる。 */
public record SamplingSettings(
    @Key(doc = "本筋の局面を選ぶ割合") KindRates main,
    @Key(
            doc = "枝の中の、分かれた席の局面を選ぶ割合",
            value =
                "{tsumo = 0.08, ron = 0.08, riichi = 0.08, response = 0.015, discard = 0.015,"
                    + " other = 0.008}")
        KindRates branch,
    @Key(doc = "枝から枝へ分かれる深さの上限", value = "3") @Range(min = 1, max = 8) int depth,
    @Key(doc = "代表の手に加える手の数") KindCounts others,
    @Key(doc = "加える手を価値に応じて選ぶ時の温度", value = "0.005") @Range(min = 0, minInclusive = false)
        double spread,
    @Key(doc = "加える手を選ぶ確率のうち、価値に関わらず一様に配る割合", value = "0.25") @Range(min = 0, max = 1) double stray,
    @Key(doc = "加える手を選ぶ確率のうち、価値の低い手ほど多く配る割合", value = "0.75") @Range(min = 0, max = 1) double far,
    @Key(doc = "割合にいつも掛ける倍率", value = "0.5") @Range(min = 0, minInclusive = false) double base,
    @Key(doc = "残り牌が少ないほど、割合に掛ける倍率へ足す分", value = "0.5") @Range(min = 0) double late,
    @Key(doc = "選ぶ手が割れているほど、割合に掛ける倍率へ足す分", value = "0.5") @Range(min = 0) double contested) {

  public SamplingSettings {
    if (Arrays.stream(Kind.values()).allMatch(kind -> main.of(kind) == 0)) {
      throw new IllegalArgumentException("main must select at least one kind of decision");
    }
    if (stray + far > 1) {
      throw new IllegalArgumentException("stray and far must not add up to more than 1");
    }
  }

  /**
   * 割合に掛ける倍率。
   *
   * @param wall 残り牌の、配牌を終えた時に対する割合
   * @param top 最も選ばれやすい手の確率
   */
  public double gate(double wall, double top) {
    return base + late * (1 - Math.clamp(wall, 0., 1.)) + contested * Math.min(1, 4 * (1 - top));
  }
}
