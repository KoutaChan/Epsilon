package com.epsilon.agent.play;

import com.epsilon.mahjong.engine.EngineDecisionKind;
import com.epsilon.mahjong.util.SeedMixer;
import java.util.Arrays;

/**
 * 同じ牌山を別の席の割り当てで打つときの共通乱数。局のキー、席、判断の種類と序数で判断のキーを作る。
 * 応答できる席の数でずれる判断 ID は使わず、席ごとに手番と応答を別々に数える。
 */
final class CrnKeys {
  private static final long ACTION_GAMMA = 0x9E3779B97F4A7C15L;
  private static final double UNIT = 0x1.0p-53;

  private final int[] ordinals;
  private long handKey;

  CrnKeys(int seats) {
    ordinals = new int[seats * 2];
  }

  void startHand(long key) {
    handKey = key;
    Arrays.fill(ordinals, 0);
  }

  /** 判断の序数を 1 つ進め、合法手の位置を返す。合法手が 1 つのときも序数を進める。 */
  int choose(int seat, EngineDecisionKind kind, Query query) {
    int group =
        switch (kind) {
          case TURN, POST_CALL_DAHAI -> 0;
          case RESPONSE, CHANKAN, NUKI_RESPONSE -> 1;
        };
    int ordinal = ordinals[seat * 2 + group]++;
    if (query == null) return 0;
    long coordinate = ((long) ordinal << 3) | ((long) seat << 1) | group;
    long key = SeedMixer.mix64(handKey ^ SeedMixer.mix64(coordinate));
    return select(key, query.legal(), query.sigma);
  }

  /** 判断のキーと行動の番号から一様値 U を作り、−log U / σ が最小の手を選ぶ。確率が 0 の手は選ばない。 */
  private static int select(long key, int[] legal, float[] sigma) {
    int best = -1;
    double bestRace = Double.POSITIVE_INFINITY;
    for (int slot = 0; slot < legal.length; slot++) {
      float probability = sigma[slot];
      if (!(probability > 0)) continue;
      double uniform =
          ((SeedMixer.mix64(key + (legal[slot] + 1L) * ACTION_GAMMA) >>> 11) + 0.5) * UNIT;
      double race = -Math.log(uniform) / probability;
      if (race < bestRace) {
        bestRace = race;
        best = slot;
      }
    }
    if (best < 0) throw new IllegalStateException("Policy has no positive probability");
    return best;
  }
}
