package com.epsilon.classic.campaign;

import static org.testng.Assert.assertSame;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import com.epsilon.agent.eval.ChampionStore.Champion;
import java.nio.file.Path;
import java.util.List;
import org.testng.annotations.Test;

/** 今の王者を選ぶ確率と、過去の王者を一様に選ぶこと、同じ種なら同じ相手を選ぶことを確かめる。 */
public class OpponentPoolTest {

  private static final int DRAWS = 60_000;

  /** 二項分布の標準誤差のこの倍まで、頻度が確率からずれてよい。 */
  private static final double SIGMAS = 4.5;

  private static Champion champion(String label, int version) {
    return new Champion(label, Path.of("/checkpoints", label).toAbsolutePath(), version, null);
  }

  @Test
  public void theChampionComesWithItsProbabilityAndThePastShareTheRest() {
    Champion now = champion("v00030", 30);
    List<Champion> past =
        List.of(champion("v00010", 10), champion("v00020", 20), champion("v00025", 25));
    OpponentPool pool = new OpponentPool(now, past);
    double p = 0.7;
    int[] counts = new int[past.size()];
    int champions = 0;
    for (long seed = 0; seed < DRAWS; seed++) {
      Champion drawn = pool.draw(p, seed);
      if (drawn == now) {
        champions++;
      } else {
        counts[past.indexOf(drawn)]++;
      }
    }
    assertWithin(champions, p);
    for (int count : counts) {
      assertWithin(count, (1 - p) / past.size());
    }
  }

  @Test
  public void theEdgesOfTheProbabilityAndAnEmptyPast() {
    Champion now = champion("v00002", 2);
    Champion old = champion("v00001", 1);
    OpponentPool alone = new OpponentPool(now, List.of());
    OpponentPool pool = new OpponentPool(now, List.of(old));
    for (long seed = 0; seed < 200; seed++) {
      assertSame(alone.draw(0, seed), now);
      assertSame(pool.draw(1, seed), now);
      assertSame(pool.draw(0, seed), old);
      assertSame(pool.draw(0.7, seed), pool.draw(0.7, seed));
    }
    expectThrows(IllegalArgumentException.class, () -> pool.draw(-0.1, 1));
    expectThrows(IllegalArgumentException.class, () -> pool.draw(1.1, 1));
    expectThrows(IllegalArgumentException.class, () -> pool.draw(Double.NaN, 1));
  }

  private static void assertWithin(int count, double probability) {
    double error = Math.sqrt(probability * (1 - probability) / DRAWS);
    double frequency = (double) count / DRAWS;
    assertTrue(
        Math.abs(frequency - probability) <= SIGMAS * error, frequency + " vs " + probability);
  }
}
