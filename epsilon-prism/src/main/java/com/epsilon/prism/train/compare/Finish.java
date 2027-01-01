package com.epsilon.prism.train.compare;

import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.rules.EndKind;
import com.epsilon.mahjong.rules.Variant;
import java.util.stream.IntStream;

/** 1 つの席から見た局の終わり方。3 つの問いに、それぞれ区分の番号で答える。 */
public final class Finish {

  /** 問いの数。終わり方と点、初めて聴牌するまでのおよその巡数、局が終わるまでのおよその巡数の順。 */
  public static final int QUESTIONS = 3;

  /** 1 度も聴牌しなかった席の、聴牌した時の残り牌の数。 */
  public static final int NEVER = 127;

  /** 自分の和了の、点の段の数。 */
  private static final int TIERS = 7;

  /** 自分の放銃の、点の段の数。 */
  private static final int PAID = 5;

  /** 他家のツモの、点の段の数。 */
  private static final int OTHER_DRAWN = 4;

  /** 他家どうしのロンの、点の段の数。 */
  private static final int OTHER_RON = 3;

  /**
   * 和了の点の段の分け方。
   *
   * @param bases 段ごとの、基本点の上限。最後の段には上限が無い
   * @param paid 自分の放銃の時に、段をまとめた番号
   * @param otherDrawn 他家のツモの時に、段をまとめた番号
   * @param otherRon 他家どうしのロンの時に、段をまとめた番号
   */
  private record Tiers(int[] bases, int[] paid, int[] otherDrawn, int[] otherRon) {

    /** 三人打ちは、抜いた北もドラになって点が高いので、満貫より上を細かく分ける。 */
    static Tiers of(int seats) {
      return seats == 3
          ? new Tiers(
              new int[] {640, 1280, 1999, 2000, 3000, 4000},
              new int[] {0, 1, 1, 2, 3, 4, 4},
              new int[] {0, 0, 0, 1, 2, 3, 3},
              new int[] {0, 0, 0, 1, 2, 2, 2})
          : new Tiers(
              new int[] {320, 640, 1280, 1999, 2000, 3000},
              new int[] {0, 0, 1, 1, 2, 3, 4},
              new int[] {0, 0, 1, 1, 2, 3, 3},
              new int[] {0, 0, 1, 1, 2, 2, 2});
    }

    int tier(int base) {
      int tier = 0;
      while (tier < bases.length && base > bases[tier]) tier++;
      return tier;
    }
  }

  /** およその経過巡数の区分の上限。最後の区分には上限が無い。 */
  private static final int[] TURNS = {0, 1, 2, 3, 5, 7, 10};

  private static final Finish[] RULES =
      IntStream.range(0, Variant.values().length)
          .mapToObj(i -> new Finish(Variant.values()[i].seats()))
          .toArray(Finish[]::new);

  private final int seats;
  private final Tiers tiers;

  /** 放銃の始まり。和了した相手ごとに、点の段が並ぶ。 */
  private final int paid = 2 * TIERS;

  /** 他家のツモの始まり。和了した相手ごとに、点の段が並ぶ。 */
  private final int otherDrawn;

  /** 他家どうしのロンの始まり。和了した相手ごとに、点の段が並ぶ。 */
  private final int otherRon;

  /** 聴牌で流局した時の始まり。聴牌した他家の数で分ける。 */
  private final int ready;

  /** 聴牌せずに流局した時の始まり。聴牌した他家の数で分ける。 */
  private final int notReady;

  /** 途中流局。 */
  private final int aborted;

  private Finish(int seats) {
    this.seats = seats;
    tiers = Tiers.of(seats);
    int others = seats - 1;
    otherDrawn = paid + others * PAID;
    otherRon = otherDrawn + others * OTHER_DRAWN;
    ready = otherRon + others * OTHER_RON;
    notReady = ready + seats;
    aborted = notReady + seats;
  }

  public static Finish of(Variant variant) {
    return RULES[variant.ordinal()];
  }

  /** 問いごとの区分の数。 */
  public int[] classes() {
    return new int[] {aborted + 1, TURNS.length + 2, TURNS.length + 1};
  }

  /** 局を終えた卓から読む、席 seat の終わり方と点の区分。 */
  public int kind(Engine engine, int seat) {
    var end = engine.roundEnd().outcome();
    if (end.winnerCount() == 0) {
      if (end.kind() != EndKind.EXHAUSTIVE) return aborted;
      boolean own = (end.tenpaiMask() >> seat & 1) != 0;
      return (own ? ready : notReady) + Integer.bitCount(end.tenpaiMask() & ~(1 << seat));
    }
    int winner = 0;
    for (int i = 0; i < end.winnerCount(); i++) {
      if (end.winner(i) == seat) winner = i;
    }
    int from = Math.floorMod(end.winner(winner) - seat, seats);
    return win(from, end.base(winner), end.kind() == EndKind.TSUMO, end.loser() == seat);
  }

  /**
   * 和了で終わった局の、終わり方と点の区分。
   *
   * @param from 自分から数えた、和了した席の位置。自分なら 0、下家なら 1
   * @param base 和了の基本点
   * @param drawn ツモ和了か
   * @param dealtIn 自分が放銃したか
   */
  int win(int from, int base, boolean drawn, boolean dealtIn) {
    int tier = tiers.tier(base);
    if (from == 0) return (drawn ? 0 : TIERS) + tier;
    if (drawn) return otherDrawn + (from - 1) * OTHER_DRAWN + tiers.otherDrawn[tier];
    return dealtIn
        ? paid + (from - 1) * PAID + tiers.paid[tier]
        : otherRon + (from - 1) * OTHER_RON + tiers.otherRon[tier];
  }

  /**
   * 3 つの問いの答えを書く。
   *
   * @param kind {@link #kind} の答え
   * @param remaining 手を選んだ時の残り牌の数
   * @param tenpai その後に初めて聴牌した時の残り牌の数。無ければ {@link #NEVER}
   * @param left 局が終わった時の残り牌の数
   * @param answers 書く所。at から {@link #QUESTIONS} 個
   */
  public void write(int kind, int remaining, int tenpai, int left, byte[] answers, int at) {
    int first = tenpai;
    if (first == NEVER && kind < paid) first = remaining;
    if (first == NEVER && kind >= ready && kind < notReady) first = left;
    answers[at] = (byte) kind;
    answers[at + 1] = (byte) (first == NEVER ? TURNS.length + 1 : turns(remaining - first));
    answers[at + 2] = (byte) turns(remaining - left);
  }

  /** 卓全体で引いた牌の数を席の数で割り、四捨五入して求めた、およその巡数の区分。 */
  private int turns(int drawn) {
    int turns = (2 * drawn + seats) / (2 * seats);
    int bin = 0;
    while (bin < TURNS.length && turns > TURNS[bin]) bin++;
    return bin;
  }
}
