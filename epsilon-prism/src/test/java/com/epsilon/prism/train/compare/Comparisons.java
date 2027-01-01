package com.epsilon.prism.train.compare;

import static org.testng.Assert.assertEquals;

import java.util.SplittableRandom;

/** 試験に使う、乱数で中身を埋めた比較。 */
public final class Comparisons {

  private Comparisons() {}

  /** 観測の長さと手の数が id で決まる 1 件。 */
  public static Comparison of(int id, int seats) {
    var random = new SplittableRandom(id);
    int actions = 2 + id % 9;
    var observation = new long[id % 43];
    for (int i = 0; i < observation.length; i++) observation[i] = random.nextLong();
    var compared = new byte[actions];
    for (int i = 0; i < actions; i++) compared[i] = (byte) (i + 1);
    var ranks = new float[seats * actions];
    for (int i = 0; i < ranks.length; i++) ranks[i] = (float) random.nextDouble();
    var finishes = new byte[Finish.QUESTIONS * actions];
    for (int i = 0; i < finishes.length; i++) finishes[i] = (byte) random.nextInt(8);
    Kind kind = Kind.values()[id % Kind.values().length];
    return new Comparison(
        observation, actions + 1, id % 100, kind, id % 4, 1 + id / 100f, compared, ranks, finishes);
  }

  /** 全ての欄が同じ事を確かめる。 */
  public static void assertSame(Comparison actual, Comparison expected) {
    assertEquals(actual.observation(), expected.observation());
    assertEquals(actual.legal(), expected.legal());
    assertEquals(actual.events(), expected.events());
    assertEquals(actual.kind(), expected.kind());
    assertEquals(actual.depth(), expected.depth());
    assertEquals(actual.multiplier(), expected.multiplier());
    assertEquals(actual.actions(), expected.actions());
    assertEquals(actual.ranks(), expected.ranks());
    assertEquals(actual.finishes(), expected.finishes());
  }
}
