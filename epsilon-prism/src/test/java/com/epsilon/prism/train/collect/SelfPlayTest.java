package com.epsilon.prism.train.collect;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.train.compare.Comparison;
import com.epsilon.prism.train.compare.Finish;
import com.epsilon.prism.train.compare.Kind;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.Executors;
import java.util.stream.LongStream;
import org.testng.annotations.Test;

public class SelfPlayTest {
  private static final Comparator<Comparison> ORDER =
      Comparator.comparing(Comparison::observation, Arrays::compare)
          .thenComparing(Comparison::actions, Arrays::compare)
          .thenComparingInt(Comparison::depth)
          .thenComparing(Comparison::ranks, Arrays::compare)
          .thenComparing(Comparison::finishes, Arrays::compare)
          .thenComparingDouble(Comparison::multiplier);

  private static List<Comparison> games(Variant variant, int workers, int tables, int count)
      throws Exception {
    var settings = Tables.settings(workers, tables, Math.min(4, tables), "");
    var progress = Tables.progress(variant, settings);
    Inference port = Tables.network(variant);
    try (var pool = new InferencePool(List.of(port), 32);
        var executor = Executors.newFixedThreadPool(workers)) {
      var policy = new Policy(0, 0, workers == 1 ? port : pool, null);
      progress.publish(policy);
      progress.outlook = Tables::ranks;
      var jobs =
          LongStream.range(0, workers)
              .mapToObj(
                  worker ->
                      (Callable<Void>)
                          () -> {
                            var walls =
                                Tables.walls(count)
                                    .skip(worker * count / workers)
                                    .limit(count / workers);
                            new SelfPlay(variant, settings, walls.iterator(), progress).play();
                            return null;
                          })
              .toList();
      for (var job : executor.invokeAll(jobs)) job.get();
      assertTrue(policy.idle());
    }
    var records = progress.finished();
    assertEquals(records.size(), count);
    var walls = records.stream().mapToLong(g -> g.gameId()).sorted().toArray();
    assertEquals(walls, Tables.walls(count).sorted().toArray());
    for (var game : records) {
      assertFalse(game.handEnds().isEmpty());
      int total = variant.startPoints() * variant.seats();
      for (var end : game.handEnds()) {
        int points = Variant.DEPOSIT * end.sticks();
        for (int s = 0; s < variant.seats(); s++) points += end.score(s);
        assertEquals(points, total);
      }
      assertEquals(Arrays.stream(game.finalScores()).sum(), total);
    }
    return progress.drain().stream().map(Collected::comparison).sorted(ORDER).toList();
  }

  @Test
  public void identicalWallsGiveIdenticalComparisonsAcrossWorkersTablesAndBatches()
      throws Exception {
    for (var variant : Variant.values()) {
      var serial = games(variant, 1, 1, 6);
      var parallel = games(variant, 2, 13, 6);
      assertEquals(parallel.size(), serial.size());
      assertTrue(serial.stream().anyMatch(x -> x.depth() > 0));
      boolean nuki = false;
      var view = new Observation(variant);
      int[] classes = Finish.of(variant).classes();
      for (int i = 0; i < serial.size(); i++) {
        var x = parallel.get(i);
        assertEquals(ORDER.compare(x, serial.get(i)), 0);
        view.bind(x.observation(), 0);
        assertEquals(x.legal(), view.legalActions());
        assertEquals(x.events(), view.publicEvents());
        assertEquals(x.kind(), Kind.of(view));
        assertEquals(x.ranks().length, variant.seats() * x.actions().length);
        for (int seat = 0; seat < variant.seats(); seat++) nuki |= view.nuki(seat) != 0;
        var seen = new boolean[x.legal()];
        for (int a = 0; a < x.actions().length; a++) {
          int action = x.actions()[a];
          assertFalse(seen[action]);
          seen[action] = true;
          double sum = 0;
          for (int r = 0; r < variant.seats(); r++) sum += x.ranks()[a * variant.seats() + r];
          assertEquals(sum, 1., 1e-6);
          for (int q = 0; q < classes.length; q++) {
            int label = x.finishes()[a * classes.length + q];
            assertTrue(label >= 0 && label < classes[q]);
          }
        }
        if (x.kind() == Kind.RESPONSE) assertEquals(x.actions().length, x.legal());
      }
      assertEquals(nuki, variant == Variant.TENHOU_3P);
    }
  }

  @Test
  public void aHandAndItsBranchesKeepThePolicyAndRanksTheyStartedWith() throws Exception {
    for (var variant : Variant.values()) {
      var settings = Tables.settings(1, 1, 1, "prior = [0.0]");
      var progress = Tables.progress(variant, settings);
      var network = Tables.network(variant);
      var first = new Policy[1];
      var second = new Policy[1];
      var calls = new int[2];
      int seats = variant.seats();
      double[] start = new double[seats * seats];
      double[] next = new double[seats * seats];
      for (int i = 0; i < start.length; i++) {
        start[i] = 1. / seats;
        next[i] = i % seats == 0 ? .6 : .4 / (seats - 1);
      }
      progress.outlook = table -> start.clone();
      second[0] =
          new Policy(
              1,
              31,
              (words, learners, map, answers) -> {
                assertTrue(first[0].idle());
                calls[1]++;
                network.infer(words, learners, map, answers);
              },
              null);
      first[0] =
          new Policy(
              0,
              30,
              (words, learners, map, answers) -> {
                assertEquals(calls[1], 0);
                if (calls[0]++ == 0) {
                  progress.publish(second[0]);
                  progress.outlook = table -> next.clone();
                  assertFalse(first[0].idle());
                }
                network.infer(words, learners, map, answers);
              },
              null);
      progress.publish(first[0]);
      Tables.play(variant, settings, progress, 1);
      assertTrue(first[0].idle() && second[0].idle());
      assertTrue(calls[0] > 1 && calls[1] > 1);
      var results = progress.drain();
      var view = new Observation(variant);
      boolean changed = false;
      boolean original = false;
      for (var row : results) {
        var x = row.comparison();
        view.bind(x.observation(), 0);
        boolean opening = view.kyoku() == 0 && view.honba() == 0;
        for (int i = 0; i < x.ranks().length; i += seats) {
          float chance = x.ranks()[i];
          if (chance == 0 || chance == 1) continue;
          assertEquals(chance, (float) (opening ? start : next)[0]);
          original |= opening;
          changed |= !opening;
        }
      }
      assertTrue(original && changed);
    }
  }
}
