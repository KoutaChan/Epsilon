package com.epsilon.grp.train;

import com.epsilon.grp.GrpKey;
import com.epsilon.grp.GrpState;
import com.epsilon.mahjong.rules.Variant;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import org.testng.Assert;
import org.testng.annotations.Test;

/** 学習の行の分け方（学習用と、早期終了用の検証）を確かめる。行の中身と重み、GrpKey で表せない局末の扱いも見る。 */
public class GrpRowsTest {

  private static final Variant VARIANT = Variant.TENHOU_4P;

  @Test
  public void rowsFollowTheSlicesAndTheWindow() {
    RecencyWindow window = new RecencyWindow(12, 1, 64);
    Map<Integer, List<GameRecord>> cohorts = cohorts(window);
    GrpRows.Builder builder = GrpRows.builder(VARIANT, window);
    cohorts.forEach(builder::add);
    GrpRows.Split split = builder.build();
    List<String> train = new ArrayList<>();
    List<String> stop = new ArrayList<>();
    for (int cohort = window.first(); cohort <= window.newest(); cohort++) {
      boolean stopping = cohort > window.newest() - GrpRows.STOP_COHORTS;
      for (GameRecord game : cohorts.get(cohort)) {
        boolean training = GrpSlice.of(game.gameId()) == GrpSlice.TRAIN;
        if (!training && !stopping) continue;
        for (int handEnd = 0; handEnd < game.handEnds().size(); handEnd++) {
          (training ? train : stop)
              .add(
                  row(
                      game.handEnds().get(handEnd).key(),
                      game.realizedPermutation(handEnd),
                      cohort));
        }
      }
    }
    Assert.assertEquals(rows(split.train()), train);
    Assert.assertEquals(rows(split.stop()), stop);
    Assert.assertEquals(split.train().excluded(), 0);
    for (int row = 0; row < split.train().size(); row++) {
      int cohort = split.train().cohort(row);
      Assert.assertEquals(split.train().weight(row), (float) window.weight(cohort));
      GrpState state = GrpState.ofKey(VARIANT, split.train().key(row));
      Assert.assertEquals(state.key(), split.train().key(row));
    }
  }

  @Test
  public void tablesOutsideTheKeyAreCountedAndLeftOut() {
    GrpState deep = new GrpState(VARIANT, 5, 64, 0, new int[] {25_000, 25_000, 25_000, 25_000});
    GrpState plain = new GrpState(VARIANT, 6, 0, 0, new int[] {30_000, 25_000, 25_000, 20_000});
    Assert.assertEquals(deep.key(), GrpKey.NONE);
    int[] finalScores = {40_000, 30_000, 20_000, 10_000};
    GameRecord game =
        new GameRecord(VARIANT, idOf(GrpSlice.TRAIN), List.of(deep, plain), finalScores);
    GrpRows rows =
        GrpRows.builder(VARIANT, new RecencyWindow(5, 1, 8)).add(5, List.of(game)).build().train();
    Assert.assertEquals(rows.size(), 1);
    Assert.assertEquals(rows.excluded(), 1);
    Assert.assertEquals(rows.key(0), plain.key());
    Assert.assertEquals(rows.totalWeight(), 1.0);
  }

  @Test
  public void buildersCheckTheirCohortsAndGames() {
    RecencyWindow window = new RecencyWindow(10, 1, 64);
    GrpRows.Builder builder = GrpRows.builder(VARIANT, window);
    builder.add(10, List.of());
    Assert.assertThrows(IllegalArgumentException.class, () -> builder.add(10, List.of()));
    Assert.assertThrows(IllegalArgumentException.class, () -> builder.add(5, List.of()));
    Assert.assertThrows(IllegalArgumentException.class, () -> builder.add(11, List.of()));
    GameRecord three = new GameRecord(Variant.TENHOU_3P, 1, List.of(), new int[3]);
    Assert.assertThrows(IllegalArgumentException.class, () -> builder.add(9, List.of(three)));
    Assert.assertThrows(
        IllegalArgumentException.class, () -> GrpRows.builder(VARIANT, new RecencyWindow(2, 1, 8)));
  }

  /** 範囲のコホートごとに 120 半荘を打ち、コホートの昇順に並べて返す。 */
  private static Map<Integer, List<GameRecord>> cohorts(RecencyWindow window) {
    Map<Integer, List<GameRecord>> cohorts = new TreeMap<>();
    for (int cohort = window.first(); cohort <= window.newest(); cohort++) {
      cohorts.put(cohort, TrainFixtures.simulated(VARIANT, 120, cohort * 1_000L, cohort));
    }
    return cohorts;
  }

  private static List<String> rows(GrpRows rows) {
    List<String> listed = new ArrayList<>();
    for (int row = 0; row < rows.size(); row++) {
      listed.add(row(rows.key(row), rows.permutation(row), rows.cohort(row)));
    }
    return listed;
  }

  private static String row(long key, int permutation, int cohort) {
    return Long.toHexString(key) + "/" + permutation + "/" + cohort;
  }

  private static long idOf(GrpSlice slice) {
    long gameId = 0;
    while (GrpSlice.of(gameId) != slice) {
      gameId++;
    }
    return gameId;
  }
}
