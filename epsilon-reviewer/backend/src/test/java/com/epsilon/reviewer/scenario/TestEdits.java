package com.epsilon.reviewer.scenario;

import java.util.List;
import java.util.stream.Stream;

/** もしものテストで使う変更。 */
public final class TestEdits {
  /** 変更の無いもしも。評価は、保存した解析の判断と同じになる。 */
  public static final ScenarioEdits NONE = new ScenarioEdits(null, null, null, null, null, null);

  private TestEdits() {}

  public static ScenarioEdits rivers(RiverEdit... edits) {
    return new ScenarioEdits(List.of(edits), null, null, null, null, null);
  }

  public static ScenarioEdits dora(DoraEdit... edits) {
    return new ScenarioEdits(null, List.of(edits), null, null, null, null);
  }

  public static ScenarioEdits hand(HandEdit... edits) {
    return new ScenarioEdits(null, null, List.of(edits), null, null, null);
  }

  /** {@code first} の牌の変更の後に {@code second} の牌の変更を並べた変更。点・本場・供託は変えない。 */
  public static ScenarioEdits merge(ScenarioEdits first, ScenarioEdits second) {
    return new ScenarioEdits(
        Stream.concat(first.rivers().stream(), second.rivers().stream()).toList(),
        Stream.concat(first.dora().stream(), second.dora().stream()).toList(),
        Stream.concat(first.hand().stream(), second.hand().stream()).toList(),
        null,
        null,
        null);
  }
}
