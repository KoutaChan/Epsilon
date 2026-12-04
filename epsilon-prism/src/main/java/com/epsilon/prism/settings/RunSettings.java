package com.epsilon.prism.settings;

import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Presence;
import com.epsilon.mahjong.rules.RankUtility;
import com.epsilon.mahjong.rules.Variant;
import java.util.Objects;

/**
 * run のセクション。どのキーも、run の途中では変えられない。
 *
 * @param variant ルール（四人打ちか三人打ちか）。そのルールの PRISM のモジュールが jar に無ければ、設定を読み込めない
 * @param seed 牌山、抽選、ネットワークの初期値に使う乱数の種
 * @param utility 局末の値 Φ と評価の卓が最終順位に付ける効用
 */
public record RunSettings(
    @Key(doc = "ルール（四人打ちか三人打ちか）", presence = Presence.REQUIRED) Variant variant,
    @Key(doc = "牌山、抽選、ネットワークの初期値に使う乱数の種", presence = Presence.REQUIRED) long seed,
    @Key(doc = "局末の値 Φ と評価の卓が最終順位に付ける効用", value = "TENHOU") RankUtility utility) {

  public RunSettings {
    Objects.requireNonNull(variant, "variant");
    Objects.requireNonNull(utility, "utility");
  }
}
