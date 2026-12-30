package com.epsilon.reviewer.scenario;

import com.epsilon.agent.observe.ObservationSchema;
import com.epsilon.mahjong.rules.Variant;

/** もしもの点と棒の範囲。推論に渡す O に書ける範囲と同じ。 */
final class ScenarioLimits {
  static final int POINT_UNIT = ObservationSchema.POINT_UNIT;
  static final int MIN_SCORE = Short.MIN_VALUE * POINT_UNIT;
  static final int MAX_SCORE = Short.MAX_VALUE * POINT_UNIT;
  static final int MAX_HONBA = ObservationSchema.MAX_HONBA;

  private ScenarioLimits() {}

  /** 供託の本数の上限（全員の配給原点を棒にした数）。 */
  static int maxKyotaku(Variant variant) {
    return variant.seats() * variant.startPoints() / Variant.DEPOSIT;
  }
}
