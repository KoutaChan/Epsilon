package com.epsilon.prism.core;

import com.epsilon.prism.core.CrnSeeds.Domain;
import java.util.Arrays;

/**
 * ラベル行の候補のうち、値を測る手の配り方。候補は同値な打牌の組ごとに 1 つの手で、s の上位の手と打った手は必ず測り、残りの手は手ごとに
 * 独立に同じ確率で測る。配り方は s・p0・打った手・乱数だけで決まり、局の結果には依らない。
 *
 * <p>s の順位は {@link Greedy#before} で決め、同点は組の代表（組の中で番号の最も小さい手）の位置で割る。残りの手を測るかの乱数は、
 * 経路の乱数のキー・判断 ID・組の代表の位置のハッシュ（{@link Domain#ALLOCATION}）で、進行の乱数の列は進めない。
 *
 * @param always 必ず測る手（候補の並びの順）
 * @param sampled 残りの手のうち、乱数が当たって測る手（候補の並びの順）
 * @param skipped 残りの手のうち、測らない手（候補の並びの順）
 */
public record Allocation(int[] always, int[] sampled, int[] skipped) {

  /**
   * 候補を、必ず測る手・乱数が当たって測る手・測らない手に分ける。
   *
   * @param candidates 候補の手の位置（同値な打牌の組ごとに 1 つ。打った手を含む）
   * @param representatives 候補ごとの、組の代表の位置（{@code candidates} と同じ並び）
   * @param scores 合法手ごとの s
   * @param prior 合法手ごとの p0
   * @param played 打った手の位置
   * @param top 必ず測る、s の上位の手の数
   * @param rest 残りの手を測る確率
   * @param key 経路の乱数のキー
   * @param decisionId 判断 ID
   * @return 分けた結果
   * @throws IllegalArgumentException 打った手が候補に無いとき
   */
  public static Allocation of(
      int[] candidates,
      int[] representatives,
      float[] scores,
      float[] prior,
      int played,
      int top,
      double rest,
      long key,
      long decisionId) {
    int n = candidates.length;
    int[] ranks = ranks(representatives, scores, prior);
    int[] always = new int[n];
    int[] sampled = new int[n];
    int[] skipped = new int[n];
    int alwaysCount = 0;
    int sampledCount = 0;
    int skippedCount = 0;
    boolean found = false;
    for (int i = 0; i < n; i++) {
      int action = candidates[i];
      found |= action == played;
      if (ranks[i] < top || action == played) always[alwaysCount++] = action;
      else if (coin(key, decisionId, representatives[i]) < rest) sampled[sampledCount++] = action;
      else skipped[skippedCount++] = action;
    }
    if (!found) throw new IllegalArgumentException("Played action " + played + " is no candidate");
    return new Allocation(
        Arrays.copyOf(always, alwaysCount),
        Arrays.copyOf(sampled, sampledCount),
        Arrays.copyOf(skipped, skippedCount));
  }

  /**
   * 候補ごとの s の順位（0 が最も上）を返す。
   *
   * @param representatives 候補ごとの、組の代表の位置
   * @param scores 合法手ごとの s
   * @param prior 合法手ごとの p0
   * @return 候補と同じ並びの順位
   */
  public static int[] ranks(int[] representatives, float[] scores, float[] prior) {
    int n = representatives.length;
    int[] ranks = new int[n];
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++)
        if (j != i && Greedy.before(representatives[j], representatives[i], scores, prior))
          ranks[i]++;
    return ranks;
  }

  /** 残りの手を測るかを決める、[0, 1) の一様な乱数。 */
  public static double coin(long key, long decisionId, int representative) {
    return CrnSeeds.coin(key, Domain.ALLOCATION, decisionId, representative);
  }

  /** 値を測る手（必ず測る手と、乱数が当たった手）を昇順に並べて返す。 */
  public int[] measured() {
    int[] measured = Arrays.copyOf(always, always.length + sampled.length);
    System.arraycopy(sampled, 0, measured, always.length, sampled.length);
    Arrays.sort(measured);
    return measured;
  }
}
