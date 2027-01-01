package com.epsilon.prism.train.collect;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertNotNull;
import static org.testng.Assert.assertNull;
import static org.testng.Assert.assertThrows;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.settings.SettingsException;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.train.compare.SpreadInputs;
import org.testng.annotations.Test;

public class SamplerTest {
  private static CollectSettings settings(double rate, double offer) {
    return Tables.settings(
        1,
        48,
        12,
        """
        prior = [0.0]
        sampling.depth = 1
        sampling.base = 1.0
        sampling.late = 0.0
        sampling.contested = 0.0
        sampling.main = { tsumo = %1$s, ron = %1$s, riichi = %1$s, response = %1$s, discard = %1$s, other = %1$s }
        worth.offer = %2$s
        worth.trust = 1.0
        """
            .formatted(rate, offer));
  }

  @Test
  public void settingsKeepRatesAndWorkerLimitsInRange() {
    assertThrows(SettingsException.class, () -> Tables.settings(1, 1, 2, ""));
    assertThrows(SettingsException.class, () -> Tables.settings(1, 1, 1, "sampling.stray = 1.0"));
    assertThrows(SettingsException.class, () -> Tables.settings(1, 1, 1, "worth.offer = 0.5"));
    var settings = settings(1, 1);
    var sampler = Tables.progress(Variant.TENHOU_4P, settings).sampler;
    var worth = settings.worth();
    assertEquals(sampler.trust(worth.begin()), 0.);
    assertEquals(sampler.trust(worth.begin() + 1), 1. / worth.ramp());
    assertEquals(sampler.trust(worth.begin() + worth.ramp() + 1), worth.trust());
  }

  @Test
  public void weightingAfterSeeingTheHandRestoresTheMeanOverAllDecisions() throws Exception {
    for (var variant : Variant.values()) {
      var full = settings(1, 1);
      var progress = Tables.progress(variant, full);
      progress.outlook = Tables::ranks;
      progress.publish(new Policy(0, 1, Tables.network(variant), null));
      Tables.play(variant, full, progress, 16);
      var all = progress.drain();
      var sampler = progress.sampler;
      assertNull(sampler.late());
      sampler.learn(all);
      progress.late = sampler.late();
      assertNotNull(progress.late);
      double rate = .25;
      Tables.play(variant, settings(rate, 4), progress, 16);
      var sample = progress.drain();
      assertTrue(sample.stream().anyMatch(d -> d.comparison().multiplier() != 1));
      var work = new LateSelection.Work(new SpreadInputs(variant).size());
      double[] target = new double[3];
      double[] actual = new double[3];
      double[] variance = new double[3];
      for (var d : all) {
        var y = outcomes(d, progress.utilities);
        double probability = probability(d, rate, progress.late, work);
        for (int i = 0; i < y.length; i++) {
          target[i] += y[i];
          // 選択確率が p のとき、選んだ行の y/p を足す推定量の分散は y²(1−p)/p。
          variance[i] += y[i] * y[i] * (1 - probability) / probability;
        }
      }
      for (var d : sample) {
        var y = outcomes(d, progress.utilities);
        double weight = d.comparison().multiplier() / rate;
        assertEquals(weight, 1 / probability(d, rate, progress.late, work), 1e-5);
        for (int i = 0; i < y.length; i++) actual[i] += y[i] * weight;
      }
      for (int i = 0; i < actual.length; i++) {
        assertEquals(
            actual[i] / all.size(),
            target[i] / all.size(),
            4 * Math.sqrt(variance[i]) / all.size());
      }
    }
  }

  private static double probability(
      Collected row, double rate, LateSelection late, LateSelection.Work work) {
    return Math.min(
        1, rate * late.height(row.clues(), row.comparison().actions().length - 1, work));
  }

  private static double[] outcomes(Collected row, double[] utilities) {
    var x = row.comparison();
    double difference = x.utility(1, utilities) - x.utility(0, utilities);
    return new double[] {1, difference, difference * difference};
  }

  @Test
  public void worthFitsTheRequestedBudgetAndChoosesOneDistinctRival() throws Exception {
    for (var variant : Variant.values()) {
      var settings = settings(1, 1);
      var progress = Tables.progress(variant, settings);
      var network = Tables.network(variant);
      progress.outlook = Tables::ranks;
      progress.publish(new Policy(0, 1, network, null));
      Tables.play(variant, settings, progress, 10);
      var done = progress.drain();
      var sampler = Tables.progress(variant, settings).sampler;
      int version = settings.worth().begin() + settings.worth().ramp();
      assertFalse(sampler.ready(version));
      sampler.learn(done);
      for (var row : done) sampler.offer(row.comparison().observation());
      assertNull(sampler.prepare(settings.worth().begin(), network));
      var worth = sampler.prepare(version, network);
      assertNotNull(worth);
      progress.publish(new Policy(1, version, network, worth));
      Tables.play(variant, settings, progress, 10);
      var view = new Observation(variant);
      double cost = 0;
      for (var result : progress.drain()) {
        var x = result.comparison();
        view.bind(x.observation(), 0);
        assertEquals(x.actions().length, 2);
        assertTrue(view.representative(x.actions()[0]) != view.representative(x.actions()[1]));
        cost += worth.cost(Worth.bin(view, x.kind()));
      }
      double wanted = settings.worth().spend();
      assertEquals(cost / done.size(), wanted, wanted * .2);
    }
  }
}
