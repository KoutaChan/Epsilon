package com.epsilon.prism.train.collect;

import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Range;
import com.epsilon.prism.train.compare.Kind;

/** 局面の種類ごとの割合。 */
public record KindRates(
    @Key(doc = "ツモ和了できる局面", value = "0.46") @Range(min = 0, max = 1) double tsumo,
    @Key(doc = "ロンできる局面", value = "0.46") @Range(min = 0, max = 1) double ron,
    @Key(doc = "立直できる局面", value = "0.5") @Range(min = 0, max = 1) double riichi,
    @Key(doc = "鳴きか見送りを選ぶ局面", value = "0.12") @Range(min = 0, max = 1) double response,
    @Key(doc = "打牌だけを選ぶ局面", value = "0.15") @Range(min = 0, max = 1) double discard,
    @Key(doc = "槓や抜きなどもできる局面", value = "0.05") @Range(min = 0, max = 1) double other) {

  public double of(Kind kind) {
    return switch (kind) {
      case TSUMO -> tsumo;
      case RON -> ron;
      case RIICHI -> riichi;
      case RESPONSE -> response;
      case DISCARD -> discard;
      case OTHER -> other;
    };
  }
}
