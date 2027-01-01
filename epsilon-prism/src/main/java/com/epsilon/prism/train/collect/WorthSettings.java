package com.epsilon.prism.train.collect;

import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Range;

/** 打ち比べる値打ちの見積もりで、局面と相手の手を選ぶ割合と費用。 */
public record WorthSettings(
    @Key(doc = "見積もりで選ぶ割合の上限。残りは局面の種類ごとの割合で選ぶ", value = "0.9") @Range(min = 0, max = 1)
        double trust,
    @Key(doc = "見積もりを使い始める前の、最後の方策の番号", value = "12") @Range(min = 0) int begin,
    @Key(doc = "使い始めてから trust に届くまでの、方策の公開の回数", value = "12") @Range(min = 1) int ramp,
    @Key(doc = "局面と相手の手を選ぶ重みを、値打ちの何乗にするか", value = "0.5") @Range(min = 0, max = 4) double power,
    @Key(doc = "本筋の判断 1 回あたりに、打ち比べに使う判断の数", value = "5.0")
        @Range(min = 0, minInclusive = false, max = 100)
        double spend,
    @Key(doc = "枝の中の局面を選ぶ確率に掛ける倍率", value = "0.2") @Range(min = 0, max = 1) double deep,
    @Key(doc = "価値の誤差の大きさ。その局面の結果の標準偏差を 1 とする", value = "0.06")
        @Range(min = 0, minInclusive = false)
        double error,
    @Key(doc = "比較 1 件を学ぶ費用。判断の数に直した値", value = "23.0") @Range(min = 0) double row,
    @Key(doc = "打ち比べる数の何倍の局面を控えておき、局の結果を見てから選ぶか。1 なら結果を見ずに選ぶ", value = "4.0")
        @Range(min = 1, max = 10)
        double offer) {}
