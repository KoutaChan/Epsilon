package com.epsilon.prism.train.collect;

import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.util.SeedMixer;
import com.epsilon.prism.Limits;
import com.epsilon.prism.core.AgariOrder;
import com.epsilon.prism.train.compare.Kind;

/** 方策の価値から手を選ぶ。枝では、本筋と同じ乱数を使い、僅差なら本筋の手に寄せる。 */
final class Exploration {
  private static final long COUPLE = 0x636f75706c65L;
  private static final long STEP = 0x73746570L;

  /** 配列は次の判断まで使える。 */
  record Decision(
      Kind kind,
      Action.Type[] types,
      double[] values,
      double[] total,
      double[] probabilities,
      int chosen) {}

  /** 合法手の数ごとに、判断の途中の値を置く場所を使い回す。 */
  private record Work(
      Action.Type[] types, double[] values, double[] total, double[] probabilities) {
    Work(int count) {
      this(new Action.Type[count], new double[count], new double[count], new double[count]);
    }
  }

  private final Work[] work = new Work[Limits.MAX_LEGAL_ACTIONS + 1];
  private final CollectSettings settings;
  private final OpeningPrior prior;
  private final AgariOrder order;

  Exploration(Variant variant, CollectSettings settings) {
    this.settings = settings;
    prior = new OpeningPrior(variant);
    order = new AgariOrder(variant);
  }

  static long step(int seat, long stage) {
    return SeedMixer.derive(STEP, seat, stage);
  }

  Decision decide(
      Observation o,
      Answers answers,
      int row,
      int version,
      Engine engine,
      int slot,
      long wall,
      int round,
      LongIntMap guide) {
    int count = o.legalActions();
    if (work[count] == null) work[count] = new Work(count);
    var scratch = work[count];
    var values = scratch.values;
    answers.read(row, values);
    var types = scratch.types;
    for (int i = 0; i < values.length; i++) types[i] = o.action(i).type();
    var kind = Kind.of(types);
    double[] total = values;
    double scale = settings.prior(version);
    if (scale != 0 && (version == 0 || choosesTile(kind, types))) {
      total = scratch.total;
      System.arraycopy(values, 0, total, 0, count);
      prior.apply(o, types, scale, total);
    }
    double temperature =
        kind == Kind.RESPONSE ? settings.responseTemperature() : settings.temperature();
    var p = scratch.probabilities;
    policy(total, temperature, order.of(o), p);
    var decisions = engine.decisions();
    int seat = decisions.seat(slot);
    long stage = Games.stage(engine, slot);
    long key = SeedMixer.derive(Games.POLICY_SEED, COUPLE, wall, round, seat, stage);
    int chosen = Games.draw(p, decisions, slot, key);
    if (guide != null && settings.follow() > 0) {
      int move = guide.get(step(seat, stage));
      if (move != LongIntMap.NONE) {
        int same = Games.index(decisions, slot, move);
        if (same >= 0 && p[same] > 0 && close(total, p, same)) chosen = same;
      }
    }
    return new Decision(kind, types, values, total, p, chosen);
  }

  /** 打つ牌を選ぶ局面か。北を抜ける局面も、抜かずに打つ牌を選べるので含める。 */
  private static boolean choosesTile(Kind kind, Action.Type[] types) {
    if (kind == Kind.DISCARD) return true;
    if (kind != Kind.OTHER) return false;
    for (var type : types) if (type == Action.Type.NUKI) return true;
    return false;
  }

  private boolean close(double[] total, double[] p, int action) {
    double high = Double.NEGATIVE_INFINITY;
    for (int i = 0; i < p.length; i++) if (p[i] > 0) high = Math.max(high, total[i]);
    return high - total[action] <= settings.follow();
  }

  /** 事前分布を足した価値から、和了の順序で打てない手を除いた確率を p へ書く。 */
  private void policy(double[] value, double temperature, AgariOrder.Order guard, double[] p) {
    double high = Double.NEGATIVE_INFINITY;
    double total = 0;
    int allowed = 0;
    for (int i = 0; i < value.length; i++)
      if (guard.allows(i)) {
        high = Math.max(high, value[i]);
        allowed++;
      }
    for (int i = 0; i < p.length; i++)
      if (guard.allows(i)) total += p[i] = Math.exp((value[i] - high) / temperature);
      else p[i] = 0;
    if (!(total > 0) || !Double.isFinite(total))
      throw new IllegalStateException("Invalid probability sum: " + total);
    for (int i = 0; i < p.length; i++)
      if (guard.allows(i))
        p[i] = (1 - settings.uniform()) * (p[i] / total) + settings.uniform() / allowed;
  }
}
