package com.epsilon.prism.train;

import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Range;
import java.util.List;

/** 方策を公開する時期と、学習率の上げ下げ。行数は、1 本のネットワークが読んだ比較の数で数える。 */
public record ScheduleSettings(
    @Key(doc = "初めの区間で、公開から次の公開までに更新する回数。最後の値を使い続ける", value = "[24, 32, 48, 64, 64, 96, 96, 128]")
        List<@Range(min = 1) Integer> steps,
    @Key(doc = "初めの区間の行数。その後は 1 周期ごとに 1 回だけ公開する", value = "6000000") @Range(min = 0) long first,
    @Key(doc = "周期が終わる行数の、始まる行数に対する倍率の上限", value = "2.0") @Range(min = 1, minInclusive = false)
        double growth,
    @Key(doc = "周期の行数。growth の上限までの間は、これより短い", value = "200000000") @Range(min = 1) long span,
    @Key(doc = "周期の行数を、それまでに読んだ行数のこの割合まで広げる", value = "0.08") @Range(min = 0, max = 1) double share,
    @Key(doc = "初めの区間の公開の前に、学習率を下げる更新の割合", value = "0.3")
        @Range(min = 0, minInclusive = false, max = 1)
        double tail,
    @Key(doc = "周期のうち、学習率を下げる終わりの割合", value = "0.4") @Range(min = 0, minInclusive = false, max = 1)
        double cooling,
    @Key(doc = "下げ終わりの学習率の倍率", value = "0.02") @Range(min = 0, minInclusive = false, max = 1)
        double floor,
    @Key(doc = "学習率を保つ行数。これより後は、行数の power 乗に反比例させる", value = "20000000") @Range(min = 1) long hold,
    @Key(doc = "行数に応じた下げ方。0 なら下げない", value = "0.4") @Range(min = 0, max = 1.5) double power,
    @Key(doc = "学習を終える行数。0 なら、止めるまで続ける", value = "0") @Range(min = 0) long until) {

  public ScheduleSettings {
    if (steps.isEmpty()) throw new IllegalArgumentException("steps must list at least one count");
  }
}
