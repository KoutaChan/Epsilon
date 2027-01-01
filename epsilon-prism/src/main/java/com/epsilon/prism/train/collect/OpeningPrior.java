package com.epsilon.prism.train.collect;

import com.epsilon.agent.facts.SeatFacts;
import com.epsilon.agent.facts.TileCounts;
import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.Limits;
import com.epsilon.prism.input.AfterHand;
import com.epsilon.prism.input.ShapeAnalysis;
import java.util.Arrays;

/**
 * 学び始めの打ち方。打牌全体・鳴き全体・そのほかの 1 手ずつに同じ確率を配る。
 * 打牌の中では向聴 1 つで −4、受け入れ 1 枚で +0.05 を対数の重みに足す。
 */
final class OpeningPrior {
  private final SeatFacts facts;
  private final TileCounts tiles;
  private final AfterHand current = new AfterHand();
  private final AfterHand after = new AfterHand();
  private final ShapeAnalysis shape;
  private final float tileCount;
  private final double[] weights = new double[Limits.MAX_LEGAL_ACTIONS];

  OpeningPrior(Variant variant) {
    facts = new SeatFacts(variant);
    tiles = new TileCounts(variant);
    shape = new ShapeAnalysis(variant);
    tileCount = variant.tiles().size();
  }

  private static boolean discard(Action.Type type) {
    return type == Action.Type.DAHAI || type == Action.Type.RIICHI_DAHAI;
  }

  private static boolean call(Action.Type type) {
    return type == Action.Type.CHI || type == Action.Type.PON;
  }

  /** 確率を FP32 に丸めてから対数を取り、倍率を掛けて価値に足す。 */
  void apply(Observation o, Action.Type[] types, double scale, double[] values) {
    int discards = 0;
    int calls = 0;
    for (var type : types) {
      if (discard(type)) discards++;
      if (call(type)) calls++;
    }
    Arrays.fill(weights, 0, types.length, 0);
    if (discards > 1) weigh(o, types, discards);
    double discardShift = discards > 1 && discards < types.length ? Math.log(discards) : 0;
    double callShift = calls > 1 && calls < types.length ? Math.log(calls) : 0;
    double high = Double.NEGATIVE_INFINITY;
    for (int i = 0; i < types.length; i++) {
      if (discard(types[i])) weights[i] -= discardShift;
      if (call(types[i])) weights[i] -= callShift;
      high = Math.max(high, weights[i]);
    }
    double sum = 0;
    for (int i = 0; i < types.length; i++) sum += weights[i] = Math.exp(weights[i] - high);
    for (int i = 0; i < types.length; i++) {
      values[i] += scale * Math.log(Math.max(1e-20, (float) (weights[i] / sum)));
    }
  }

  private void weigh(Observation o, Action.Type[] types, int discards) {
    facts.load(o);
    tiles.load(o);
    current.loadCurrent(o, tiles, facts);
    shape.reset();
    double high = Double.NEGATIVE_INFINITY;
    for (int i = 0; i < types.length; i++) {
      if (!discard(types[i])) continue;
      after.copyFrom(current);
      after.discard(o.action(i));
      shape.analyze(after, tiles, o.action(i).tile());
      // 正規化してから元の単位に戻す所まで、特徴を FP32 で計算する。
      float shanten = 9 * ((shape.minimum() + 1f) / 9) - 1;
      float ukeire = tileCount * (shape.liveUkeire() / tileCount);
      weights[i] = -4. * shanten + .05 * ukeire;
      high = Math.max(high, weights[i]);
    }
    double sum = 0;
    for (int i = 0; i < types.length; i++) {
      if (discard(types[i])) sum += Math.exp(weights[i] - high);
    }
    double normalizer = high + Math.log(sum) - Math.log(discards);
    for (int i = 0; i < types.length; i++) {
      if (discard(types[i])) weights[i] -= normalizer;
    }
  }
}
