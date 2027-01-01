package com.epsilon.prism.train.collect;

import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Range;
import com.epsilon.prism.train.compare.Kind;

/** 局面の種類ごとの手の数。鳴きか見送りを選ぶ局面は全ての手を打ち比べるので、ここには無い。 */
public record KindCounts(
    @Key(doc = "ツモ和了できる局面", value = "0") @Range(min = 0, max = 13) int tsumo,
    @Key(doc = "ロンできる局面", value = "0") @Range(min = 0, max = 13) int ron,
    @Key(doc = "立直できる局面", value = "1") @Range(min = 0, max = 13) int riichi,
    @Key(doc = "打牌だけを選ぶ局面", value = "1") @Range(min = 0, max = 13) int discard,
    @Key(doc = "槓や抜きなどもできる局面", value = "1") @Range(min = 0, max = 13) int other) {

  public int of(Kind kind) {
    return switch (kind) {
      case TSUMO -> tsumo;
      case RON -> ron;
      case RIICHI -> riichi;
      case RESPONSE -> 0;
      case DISCARD -> discard;
      case OTHER -> other;
    };
  }
}
