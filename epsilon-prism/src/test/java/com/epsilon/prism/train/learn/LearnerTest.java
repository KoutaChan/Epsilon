package com.epsilon.prism.train.learn;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;

import ai.djl.Device;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.util.SeedMixer;
import com.epsilon.prism.model.SmallModel;
import com.epsilon.prism.train.compare.Comparison;
import com.epsilon.prism.train.run.StateFile;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.testng.annotations.Test;

/** 配布前の FP32 の重みで、並べ方と中断の有無による違いを測る。 */
public class LearnerTest {
  private static final long SEED = 71;
  private static final int ROWS = 4;

  private static Learner create(Variant variant, long seed, int count, int streams, int bundle) {
    var shape = new NetworkSettings(count, 2, 128, 128, 128).shape();
    return new Learner(
        Device.gpu(0),
        new SmallModel(variant, shape).header(),
        Examples.OBJECTIVE,
        Examples.update(ROWS, bundle, streams),
        seed);
  }

  private static void advance(Learner learner, List<List<Comparison>> batches, int count) {
    var fresh = new boolean[ROWS];
    Arrays.fill(fresh, true);
    var weights = new float[ROWS];
    Arrays.fill(weights, 1);
    for (int i = 0; i < count; i++) {
      var steps = new ArrayList<Step>();
      for (var batch : batches) {
        steps.add(learner.encode(batch, fresh, weights, Examples.OBJECTIVE.finish()));
      }
      learner.step(steps, .1, false);
    }
  }

  private static double distance(Parameters.Weights a, Parameters.Weights b) {
    double gap = square(a.main(), b.main()) + square(a.value(), b.value());
    return Math.sqrt(gap / (a.main().length + a.value().length));
  }

  private static double square(float[] a, float[] b) {
    double sum = 0;
    for (int i = 0; i < a.length; i++) {
      double d = a[i] - (double) b[i];
      sum += d * d;
    }
    return sum;
  }

  /**
   * 勾配を足す順は毎回違い、Adam は小さい勾配の端数も大きく動かす。同じ更新のくり返しと、比べる更新のどちらも、動いた距離の 5% より近いことを確かめる。
   */
  private static void compare(
      Parameters.Weights initial,
      Parameters.Weights expected,
      Parameters.Weights repeated,
      Parameters.Weights actual) {
    double moved = distance(initial, expected);
    double noise = distance(expected, repeated);
    double apart = distance(expected, actual);
    String detail = "moved=" + moved + ", noise=" + noise + ", apart=" + apart;
    assertTrue(noise < .05 * moved, detail);
    assertTrue(apart < .05 * moved, detail);
  }

  private static List<Parameters.Weights> train(
      Variant variant, long seed, List<List<Comparison>> batches, int streams) {
    try (var learner = create(variant, seed, batches.size(), streams, 2)) {
      advance(learner, batches, 3);
      assertEquals(learner.steps(), 3);
      assertEquals(learner.report().fresh().rows(), 3L * ROWS * batches.size());
      return learner.weights();
    }
  }

  @Test(groups = "gpu", dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void eachNetworkLearnsFromItsOwnRowsAsItWouldAlone(Variant variant) {
    var rows = Examples.rows(variant);
    var batches = new ArrayList<List<Comparison>>();
    for (int k = 0; k < 3; k++) batches.add(rows.subList(k, k + ROWS));
    var pair = train(variant, SEED, batches.subList(0, 2), 1);
    var triple = train(variant, SEED, batches, 3);
    var shape = new NetworkSettings(1, 2, 128, 128, 128).shape();
    var layout = new Parameters(shape, shape.format(variant));
    for (int k = 0; k < batches.size(); k++) {
      long seed = k == 0 ? SEED : SeedMixer.derive(SEED, 0x4d42, k);
      var initial = layout.initial(seed, 0);
      var alone = train(variant, seed, List.of(batches.get(k)), 1).getFirst();
      var repeated = train(variant, seed, List.of(batches.get(k)), 1).getFirst();
      if (k < pair.size()) compare(initial, alone, repeated, pair.get(k));
      compare(initial, alone, repeated, triple.get(k));
    }
  }

  @Test(groups = "gpu", dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void resumingBetweenAxisRefreshesMatchesUninterruptedTraining(Variant variant)
      throws Exception {
    var batches = List.of(Examples.rows(variant).subList(0, ROWS));
    var state = Files.createTempFile("learner-", ".bin");
    try {
      Parameters.Weights atSave;
      Parameters.Weights expected;
      try (var learner = create(variant, SEED, 1, 1, ROWS)) {
        advance(learner, batches, 9);
        atSave = learner.weights().getFirst();
        StateFile.write(state, learner::save);
        advance(learner, batches, 3);
        expected = learner.weights().getFirst();
      }
      var resumed = new ArrayList<Parameters.Weights>();
      for (int run = 0; run < 2; run++) {
        try (var learner = create(variant, SEED + 1 + run, 1, 1, ROWS)) {
          StateFile.read(state, learner::restore);
          assertEquals(learner.steps(), 9);
          assertEquals(distance(atSave, learner.weights().getFirst()), 0.);
          advance(learner, batches, 3);
          assertEquals(learner.steps(), 12);
          resumed.add(learner.weights().getFirst());
        }
      }
      compare(atSave, resumed.getFirst(), resumed.getLast(), expected);
    } finally {
      Files.deleteIfExists(state);
    }
  }

  @Test(groups = "gpu", dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void repeatedComparisonsImproveValueAndReduceBothAuxiliaryLosses(Variant variant) {
    var batches = List.of(Examples.rows(variant).subList(0, ROWS));
    try (var learner = create(variant, SEED, 1, 1, ROWS)) {
      advance(learner, batches, 1);
      var first = learner.report();
      advance(learner, batches, 183);
      learner.report();
      advance(learner, batches, 16);
      var last = learner.report();
      String detail = first.describe() + " -> " + last.describe();
      assertEquals(learner.steps(), 200);
      assertEquals(last.fresh().rows(), 16L * ROWS);
      assertTrue(last.fresh().objective() > first.fresh().objective(), detail);
      assertTrue(last.fresh().ranks() < first.fresh().ranks(), detail);
      for (int i = 0; i < first.finish().size(); i++) {
        assertTrue(last.finish().get(i) < first.finish().get(i), detail);
      }
    }
  }
}
