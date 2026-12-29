package com.epsilon.reviewer.scenario;

import com.google.gson.annotations.SerializedName;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;

/**
 * 変更のために、判断の時点の状況が元の局面から変わった所 1 つ。
 *
 * @param seat 変わった席。ダブル立直と一発だけが持ち、ほかは null
 * @param gained その状況になったなら true、その状況でなくなったなら false
 * @param furiten 今の振聴の種類。振聴になったときだけ持つ
 */
public record ScenarioWarning(Kind kind, Integer seat, boolean gained, Furiten furiten) {
  /** 重い種類の変化が少ない方を小さいとする順。 */
  static final Comparator<List<ScenarioWarning>> LIGHTEST =
      Comparator.comparing(ScenarioWarning::counts, Arrays::compare);

  /** 種類ごとの数（重い種類から並べる）。 */
  private static int[] counts(List<ScenarioWarning> warnings) {
    int[] counts = new int[Kind.values().length];
    for (ScenarioWarning warning : warnings) counts[warning.kind.ordinal()]++;
    return counts;
  }

  /** 変わった状況の種類。判断への影響の重い順に並べる。 */
  public enum Kind {
    @SerializedName("furiten")
    FURITEN,
    @SerializedName("double_riichi")
    DOUBLE_RIICHI,
    @SerializedName("ippatsu")
    IPPATSU,
    /** 判断する席の第一打の前で、まだ誰も鳴いていない。 */
    @SerializedName("first_turn")
    FIRST_TURN,
    /** 嶺上牌か、北抜きの補充をツモった所。 */
    @SerializedName("rinshan")
    RINSHAN,
    /** 海底か河底。 */
    @SerializedName("last_tile")
    LAST_TILE,
    /** 槓ドラをめくる時点が遅れた。 */
    @SerializedName("kan_dora_delay")
    KAN_DORA_DELAY
  }

  /** 振聴の原因。 */
  public enum Furiten {
    /** 待ち牌が自分の河にある。 */
    @SerializedName("discard")
    DISCARD,
    /** 同じ巡の和了牌を見逃した。 */
    @SerializedName("temporary")
    TEMPORARY,
    /** 立直の後に和了牌を見逃した。 */
    @SerializedName("riichi")
    RIICHI
  }
}
