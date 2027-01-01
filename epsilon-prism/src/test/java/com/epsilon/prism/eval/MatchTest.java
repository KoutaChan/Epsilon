package com.epsilon.prism.eval;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertNull;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import com.epsilon.agent.eval.Arena;
import com.epsilon.agent.eval.PlayStats;
import com.epsilon.agent.eval.Split;
import com.epsilon.agent.play.TableLoop;
import com.epsilon.agent.play.TableSettings;
import com.epsilon.agent.policy.PolicyOptions;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.agent.runtime.InferenceSettings;
import com.epsilon.agent.runtime.Kernels;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.base.torch.Torch;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.Resources;
import com.epsilon.prism.model.SmallModel;
import com.epsilon.prism.play.Player;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executors;
import org.testng.annotations.Test;

public class MatchTest {

  private static final Player BOT = Player.parse("heuristic");
  private static final InferenceSettings CPU =
      new InferenceSettings(List.of("cpu"), Precision.FLOAT32, Kernels.EAGER, 8, 1, 1, 1);
  private static final TableSettings TABLE = new TableSettings(8, 2, 100);

  @Test
  public void eachLaneNeedsADeviceAWallAnActiveGameAndAWorker() {
    assertEquals(Match.lanes(2, 8, new TableSettings(1, 1, 100)), 1);
    assertEquals(Match.lanes(4, 8, new TableSettings(2, 4, 100)), 2);
    assertEquals(Match.lanes(4, 8, new TableSettings(4, 3, 100)), 3);
    assertEquals(Match.lanes(4, 2, new TableSettings(4, 4, 100)), 2);
    assertEquals(Match.lanes(1, 8, TABLE), 1);
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void everyPlacementOfIdenticalPlayersCancelsExactlyOnEachWall(Variant variant)
      throws IOException {
    var split = new Split(List.of(2, variant.seats() - 2));
    var plan = new MatchPlan(variant, split, 73, 5, 2, points(variant));
    var result = Match.play(plan, BOT, BOT, CPU, TABLE);
    assertEquals(result.games(), variant.seats() == 4 ? 12L : 6L);
    assertEquals(result.rank(), new MatchResult.Gap(0, 0));
    assertEquals(result.points(), new MatchResult.Gap(0, 0));
    assertEquals(result.candidate().rank(), (variant.seats() + 1) / 2.0);
    for (double share : result.candidate().places()) assertEquals(share, 1.0 / variant.seats());
    assertSameResults(result.candidate(), result.opponent());
    assertTrue(result.table().contains("mean points"));
    assertEquals(result.table().contains("nuki / hand"), variant.seats() == 3);
    assertEquals(result.table().contains("4th"), variant.seats() == 4);
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void anUnscoredMatchOmitsThePointsRow(Variant variant) throws IOException {
    var plan = new MatchPlan(variant, Split.oneAgainstRest(variant), 61, 1, 2, List.of());
    var result = Match.play(plan, BOT, BOT, CPU, TABLE);
    assertNull(result.points());
    assertTrue(result.table().contains("mean rank"));
    assertFalse(result.table().contains("mean points"));
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void theStandardErrorCountsWallsInsteadOfSeatPlacements(Variant variant) {
    int seats = variant.seats();
    var points = points(variant);
    var plan = new MatchPlan(variant, Split.oneAgainstRest(variant), 5, 10, 2, points);
    var tally = new MatchTally(plan);
    // 候補は最初の牌山で全て 1 位、次の牌山で全て最下位。2 標本の標準誤差は差の絶対値の半分。
    for (int wall : new int[] {1, 0}) {
      int[][] scores = new int[seats][seats];
      PlayStats[] stats = new PlayStats[seats];
      for (int candidate = 0; candidate < seats; candidate++) {
        scores[candidate][candidate] = wall == 0 ? 1 : -1;
        stats[candidate] = new PlayStats(2);
      }
      tally.accept(plan.firstWall() + wall, scores, stats);
    }
    var result = tally.result();
    assertEquals(result.rank(), new MatchResult.Gap(0, seats / 2.0));
    double total = points.stream().mapToDouble(Double::doubleValue).sum();
    double first = points.getFirst() - (total - points.getFirst()) / (seats - 1);
    double last = points.getLast() - (total - points.getLast()) / (seats - 1);
    assertEquals(result.points().mean(), (first + last) / 2, 1e-12);
    assertEquals(result.points().error(), (first - last) / 2, 1e-12);
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class, timeOut = 120_000)
  public void dividingTheWallsBetweenTwoCpuTablesPreservesAllResults(Variant variant)
      throws IOException {
    var plan = new MatchPlan(variant, Split.oneAgainstRest(variant), 19, 7, 3, points(variant));
    Path root = Files.createTempDirectory("prism-match");
    try {
      new SmallModel(variant, SmallModel.V2).save(root);
      Player candidate = Player.parse(root.toString());
      MatchResult single = Match.play(plan, candidate, BOT, CPU, TABLE);
      var tally = new MatchTally(plan);
      // 推論の設定で指定できる CPU は 1 つなので、同じ集計先へ 2 卓から渡す。
      try (var resources = new Resources();
          var threads = Executors.newFixedThreadPool(2)) {
        var first = lane(resources, plan, candidate, tally, 0, 1);
        var second = lane(resources, plan, candidate, tally, 1, 2);
        CompletableFuture.allOf(
                CompletableFuture.runAsync(first, threads),
                CompletableFuture.runAsync(second, threads))
            .join();
      }
      var parallel = tally.result();
      assertEquals(parallel.rank(), single.rank());
      assertEquals(parallel.points(), single.points());
      assertSameResults(parallel.candidate(), single.candidate());
      assertSameResults(parallel.opponent(), single.opponent());
    } finally {
      DurableFiles.delete(root);
    }
  }

  private static Runnable lane(
      Resources resources, MatchPlan plan, Player candidate, MatchTally tally, int from, int count)
      throws IOException {
    var options = PolicyOptions.of(CPU, 0);
    var first = resources.add(candidate.open(plan.variant(), options, null));
    var second = resources.add(BOT.open(plan.variant(), options, null));
    var table = resources.add(new TableLoop(new TableSettings(4, 1, 100)));
    return () -> Arena.play(table, plan.arena(first, second, from, count), tally, null);
  }

  private static void assertSameResults(MatchResult.Side actual, MatchResult.Side expected) {
    assertEquals(actual.rank(), expected.rank());
    assertEquals(actual.points(), expected.points());
    assertEquals(actual.places(), expected.places());
    assertEquals(actual.play(), expected.play());
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class, timeOut = 30_000)
  public void aPlayerReturningNaNStopsTheMatchAndReportsTheCause(Variant variant)
      throws IOException {
    Path directory = Files.createTempDirectory("prism-broken");
    try (var manager = Torch.cpu()) {
      var network = new SmallModel(variant, SmallModel.V2).create(manager);
      for (var named : network.getParameters()) {
        boolean output = named.getKey().endsWith("discardValue_output");
        if (output || named.getKey().endsWith("discardValue_hiddenBias")) {
          var array = named.getValue().getArray();
          float[] invalid = new float[Math.toIntExact(array.size())];
          // 重みは有限のまま、打牌の値を求める内積で正負の無限大を足す。
          Arrays.fill(invalid, 1e20f);
          if (output) invalid[0] = -1e20f;
          array.set(invalid);
        }
      }
      SmallModel.saveFp32(network, directory.resolve("m0"));
      Files.writeString(directory.resolve("policy.json"), "{\"version\":1}");
      var bad = Player.parse(directory.toString());
      var plan = new MatchPlan(variant, Split.oneAgainstRest(variant), 3, 4, 8, List.of());
      var failure =
          expectThrows(IllegalStateException.class, () -> Match.play(plan, BOT, bad, CPU, TABLE));
      assertEquals(failure.getMessage(), "The match failed");
      assertTrue(failure.getCause().getMessage().contains("NaN"), failure.toString());
    } finally {
      DurableFiles.delete(directory);
    }
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void aStopSignalPreventsAnActiveTableFromStartingAnotherGame(Variant variant)
      throws IOException {
    var plan = new MatchPlan(variant, Split.oneAgainstRest(variant), 3, 4, 2, List.of());
    var tally = new MatchTally(plan);
    try (var bot = BOT.open(variant, SmallModel.CPU, null);
        var loop = new TableLoop(new TableSettings(1, 1, 0))) {
      var walls = plan.arena(bot, bot, 0, plan.walls());
      var played = Arena.play(loop, walls, tally, (game, scores) -> tally.stop());
      assertTrue(tally.stopped());
      assertEquals(played.games(), 1L);
    }
  }

  private static List<Double> points(Variant variant) {
    return switch (variant) {
      case TENHOU_4P -> List.of(90., 45., 0., -135.);
      case TENHOU_3P -> List.of(90., 0., -135.);
    };
  }
}
