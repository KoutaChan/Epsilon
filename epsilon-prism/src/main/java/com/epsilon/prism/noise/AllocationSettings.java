package com.epsilon.prism.noise;

import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Presence;
import com.epsilon.agent.settings.Range;
import com.epsilon.prism.core.ClassTables;
import com.epsilon.prism.core.DecisionClass;
import java.util.Map;
import java.util.Objects;

/**
 * 分岐の配り方のセクション。全ての合法手を測るクラスのラベル行で、値を測る手を「必ず測る手」と「確率で測る手」に分ける。必ず測る手は、
 * s の上位の手と打った手。残りの手は、手ごとに独立に同じ確率で測る。同値な打牌は 1 つの手として数える。候補集合と逸脱の台は変えない。
 * ホールドアウトの半荘の行と、和了が合法な判断の行は、全ての手を測る。
 *
 * @param mode 分岐の配り方のモード
 * @param table 判断のクラスごとの配り方（書かないクラスは全ての手を測る）
 */
public record AllocationSettings(
    @Key(doc = "分岐の配り方のモード（OFF は全ての手を測る。APPLY は残りの手を確率で測る）", value = "OFF") Mode mode,
    @Key(doc = "判断のクラスごとの分岐の配り方（書かないクラスは全ての手を測る。書けるのは全ての合法手を測るクラス）")
        Map<DecisionClass, Rule> table) {

  /** 分岐の配り方のモード。 */
  public enum Mode {
    /** 全ての手を測る。 */
    OFF,
    /** 残りの手を確率で測る。 */
    APPLY
  }

  /**
   * 1 つのクラスの配り方。
   *
   * @param top 必ず測る、s の上位の手の数（打った手は、この数に入っていなくても必ず測る）
   * @param rest 残りの手を測る確率
   */
  public record Rule(
      @Key(doc = "必ず測る、s の上位の手の数", presence = Presence.REQUIRED) @Range(min = 1) int top,
      @Key(doc = "残りの手を測る確率", presence = Presence.REQUIRED)
          @Range(min = 0, minInclusive = false, max = 1)
          double rest) {

    /** 残りの手を測らないことがあるなら true。確率が 1 の配り方は、全ての手を測るのと同じ。 */
    public boolean thins() {
      return rest < 1;
    }

    /** 残りの手を測る確率を、行に書く単精度に丸めた値。残りの手はこの確率で測り、教師はこの確率で割り戻す。 */
    public float propensity() {
      return (float) rest;
    }
  }

  public AllocationSettings {
    Objects.requireNonNull(mode, "mode");
    table = ClassTables.copy(table);
  }

  /**
   * クラス {@code c} の配り方を返す。
   *
   * @return 残りの手を確率で測るクラスなら、その配り方。モードが {@link Mode#OFF} か、全ての手を測るクラスなら null
   */
  public Rule rule(DecisionClass c) {
    if (mode == Mode.OFF) {
      return null;
    }
    Rule rule = table.get(c);
    return rule != null && rule.thins() ? rule : null;
  }
}
