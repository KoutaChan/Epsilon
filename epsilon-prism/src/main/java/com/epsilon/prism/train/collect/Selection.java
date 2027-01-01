package com.epsilon.prism.train.collect;

import static com.epsilon.prism.train.collect.Games.uniform;

import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.util.SeedMixer;
import com.epsilon.prism.train.compare.Kind;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;

/** 打ち比べる局面を抽選し、打った手と比べる相手を選ぶ。 */
final class Selection {
  private static final long PICK = 0x823a1831L;
  private static final long RIVAL = 0x51c7a3L;
  private static final long SITE = 0x3e20beadL;
  private static final long BRANCH = 0x941aa97L;
  private static final long GUIDE = 0x6775696465L;

  /** 本筋では seat が −1。枝では、分かれた席の判断だけを打ち比べる。 */
  record Route(long wall, long key, int depth, int seat) {
    Route branch(long site, int action, int seat) {
      return new Route(wall, SeedMixer.derive(BRANCH, site, action), depth + 1, seat);
    }

    long site(int player, long id) {
      return SeedMixer.derive(SITE, key, wall, player, id);
    }

    double coin(int player, long id) {
      return depth == 0
          ? Games.coin(wall, player, id, true)
          : uniform(SeedMixer.derive(Games.POLICY_SEED, PICK, wall, player, id, key));
    }
  }

  /** 手の列（先頭が打った手）、結果を見ずに選ぶ確率、局の終わりまで預かる確率。 */
  record Choice(long key, List<Integer> picked, double share, double offered) {}

  private final SamplingSettings sampling;
  private final WorthSettings settings;
  private final Worth.Work scratch = new Worth.Work();

  Selection(CollectSettings settings) {
    sampling = settings.sampling();
    this.settings = settings.worth();
  }

  private boolean eligible(Route route, int seat) {
    return route.depth < sampling.depth() && (route.depth == 0 || seat == route.seat);
  }

  private static boolean guided(Worth worth, long at) {
    return worth != null && uniform(SeedMixer.derive(GUIDE, at)) < worth.trust;
  }

  private double part(Route route) {
    return route.depth == 0 ? 1 : settings.deep();
  }

  /** 射影した表現が要る判断だけ、推論に先立って選んでおく。 */
  boolean weighs(Route route, int seat, long id, Worth worth) {
    return worth != null
        && eligible(route, seat)
        && guided(worth, route.site(seat, id))
        && route.coin(seat, id) < part(route) * settings.offer();
  }

  Choice choose(
      Route route,
      int seat,
      long id,
      Worth worth,
      Observation o,
      Exploration.Decision decision,
      Answers answers,
      int row) {
    if (!eligible(route, seat)) return null;
    long at = route.site(seat, id);
    double coin = route.coin(seat, id);
    var kind = decision.kind();
    double[] p = decision.probabilities();
    int chosen = decision.chosen();
    if (guided(worth, at)) {
      double part = part(route);
      if (coin >= part * settings.offer()) return null;
      var values = worth.of(answers, row, o, kind, p, chosen, scratch);
      int rival = worth.rival(values, uniform(SeedMixer.derive(RIVAL, at)));
      if (rival < 0) return null;
      double share = part * worth.share(values);
      double offered = Math.min(1, share * settings.offer());
      return coin >= offered ? null : new Choice(at, List.of(chosen, rival), share, offered);
    }
    double rate = (route.depth == 0 ? sampling.main() : sampling.branch()).of(kind);
    if (coin >= rate * sampling.gate(0, 0) * settings.offer()) return null;
    double top = 0;
    int open = 0;
    for (double mass : p) {
      top = Math.max(top, mass);
      if (mass > 0) open++;
    }
    double remaining = o.remainingWall() / (double) o.variant().liveWall();
    double share = Math.min(1, rate * sampling.gate(remaining, top));
    double offered = Math.min(1, share * settings.offer());
    if (open < 2 || coin >= offered) return null;
    var picked =
        kind == Kind.RESPONSE
            ? every(chosen, p)
            : representatives(
                o,
                kind,
                chosen,
                p,
                decision.values(),
                decision.total(),
                decision.types(),
                SeedMixer.derive(RIVAL, at));
    return new Choice(at, picked, share, offered);
  }

  private static List<Integer> every(int chosen, double[] p) {
    var picked = new ArrayList<Integer>();
    picked.add(chosen);
    for (int b = 0; b < p.length; b++) if (b != chosen && p[b] > 0) picked.add(b);
    return picked;
  }

  /**
   * 選んだ手のほかに、まだ無い行動の種類ごとの最善と、価値に応じて無作為に選ぶ数手を選ぶ。結果は見ない。
   *
   * <p>選んだ手とツモ切りか手出しかだけが違う手は、続きがほとんど同じになるので選ばない。
   */
  private List<Integer> representatives(
      Observation observation,
      Kind kind,
      int chosen,
      double[] p,
      double[] value,
      double[] total,
      Action.Type[] types,
      long key) {
    var picked = new ArrayList<Integer>();
    picked.add(chosen);
    var seen = EnumSet.of(types[chosen]);
    p = p.clone();
    int distinct = 0;
    for (int b = 0; b < p.length; b++)
      if (p[b] > 0 && observation.representative(b) != observation.representative(chosen))
        distinct++;
    if (distinct > 0)
      for (int b = 0; b < p.length; b++)
        if (b != chosen && observation.representative(b) == observation.representative(chosen))
          p[b] = 0;
    while (true) {
      int next = best(picked, p, total, types, seen);
      if (next < 0) break;
      add(picked, seen, next, types);
    }
    // 代表が選んだ手だけなら、比べる相手を1手は選ぶ。
    int others = Math.max(sampling.others().of(kind), picked.size() == 1 ? 1 : 0);
    if (others == 0) return picked;
    var order = keys(p, value, key);
    for (int k = 0; k < others; k++) {
      int next = best(picked, p, order, types, null);
      if (next < 0) break;
      picked.add(next);
    }
    return picked;
  }

  /** 大きい順に取ると、価値の高い手・一様・価値の低い手の分布を混ぜた確率で、重ならないように抽出したのと同じになる値。 */
  private double[] keys(double[] p, double[] value, long key) {
    double spread = sampling.spread();
    double stray = sampling.stray();
    double far = sampling.far();
    double high = Double.NEGATIVE_INFINITY;
    double low = Double.POSITIVE_INFINITY;
    int allowed = 0;
    for (int b = 0; b < p.length; b++)
      if (p[b] > 0) {
        high = Math.max(high, value[b]);
        low = Math.min(low, value[b]);
        allowed++;
      }
    double upper = 0;
    double lower = 0;
    for (int b = 0; b < p.length; b++)
      if (p[b] > 0) {
        upper += Math.exp((value[b] - high) / spread);
        lower += Math.exp((low - value[b]) / spread);
      }
    var order = new double[p.length];
    for (int b = 0; b < p.length; b++) {
      double mass =
          (1 - stray - far) * Math.exp((value[b] - high) / spread) / upper
              + far * Math.exp((low - value[b]) / spread) / lower
              + stray / allowed;
      order[b] =
          Math.log(mass + 1e-300)
              - Math.log(-Math.log(uniform(SeedMixer.derive(key, b)) + 0x1p-54));
    }
    return order;
  }

  private static void add(
      List<Integer> picked, EnumSet<Action.Type> seen, int action, Action.Type[] types) {
    picked.add(action);
    seen.add(types[action]);
  }

  /** picked と、seen にある行動の種類を除いて、score が最も高い打てる手。無ければ -1。 */
  private static int best(
      List<Integer> picked,
      double[] p,
      double[] score,
      Action.Type[] types,
      EnumSet<Action.Type> seen) {
    int best = -1;
    for (int b = 0; b < p.length; b++)
      if (p[b] > 0
          && !picked.contains(b)
          && (seen == null || !seen.contains(types[b]))
          && (best < 0 || score[b] > score[best])) best = b;
    return best;
  }
}
