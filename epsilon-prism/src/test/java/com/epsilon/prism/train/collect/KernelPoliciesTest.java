package com.epsilon.prism.train.collect;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertTrue;

import ai.djl.Device;
import ai.djl.pytorch.engine.PtNDManager;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.base.torch.Torch;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.Resources;
import com.epsilon.prism.inference.PolicyCheckpoint;
import com.epsilon.prism.model.ActionReference;
import com.epsilon.prism.model.PrismNetwork;
import com.epsilon.prism.model.SmallModel;
import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.SplittableRandom;
import java.util.concurrent.Callable;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** カーネルが返す 1 本分の価値と手の表現を、同じ重みの CPU の全精度計算と比べる。 */
public class KernelPoliciesTest {
  @DataProvider
  public Object[] models() {
    var models = new ArrayList<SmallModel>();
    for (var variant : Variant.values()) {
      for (int count : new int[] {1, 2, 3})
        models.add(new SmallModel(variant, SmallModel.published(count)));
    }
    return models.toArray();
  }

  private static long[][] words(ObservationBatch batch) {
    var words = new long[batch.size()][];
    for (int i = 0; i < words.length; i++) {
      int start = batch.start(i);
      words[i] = Arrays.copyOfRange(batch.words(), start, start + batch.longs(i));
    }
    return words;
  }

  private static Projection projection() {
    var random = new SplittableRandom(427);
    var map = new float[Projection.INPUT][Projection.RANK];
    for (var row : map) {
      for (int k = 0; k < row.length; k++)
        row[k] = (float) (random.nextGaussian() / Math.sqrt(Projection.INPUT));
    }
    return new Projection(map);
  }

  private static Answers infer(Inference port, long[][] words, Projection projection)
      throws Exception {
    var answers = new Answers();
    boolean[] learners = new boolean[words.length];
    Arrays.fill(learners, true);
    port.infer(words, learners, projection, answers);
    return answers;
  }

  @Test(groups = "gpu", dataProvider = "models")
  public void valuesVectorsAndProjectionsMatchTheCpuForwardPass(SmallModel model) throws Exception {
    var root = Files.createTempDirectory("collect-actions");
    var checkpoint = new PolicyCheckpoint(root);
    try (var owner = Torch.cpu();
        var plans = new KernelPolicies(Device.gpu(0), model.variant(), 1, 5)) {
      model.save(root);
      var network = PrismNetwork.load(checkpoint.model(), owner);
      assertEquals(plans.read(checkpoint), network.networks());
      plans.publish(0, 0);
      var decisions = model.decisions();
      var rows = words(decisions);
      var map = projection();
      for (int n = 0; n < network.networks(); n++) {
        var ports = plans.ports(0, 0, n);
        var plain = infer(ports.getFirst(), rows, null);
        var projected = infer(ports.getLast(), rows, map);
        var cpu = ActionReference.of(owner, network, n, decisions);
        compare(cpu, plain, projected, map);
      }
    } finally {
      DurableFiles.delete(root);
    }
  }

  private static void compare(
      ActionReference cpu, Answers plain, Answers projected, Projection projection) {
    var reference = new Answers();
    reference.clear(1);
    int count = cpu.scores().length;
    var buffer = FloatBuffer.allocate(count + cpu.vectors().length);
    buffer.put(cpu.scores()).put(cpu.vectors());
    reference.put(0, count, buffer, 0, count, Projection.INPUT);
    var scores = new ErrorSum();
    var vectors = new ErrorSum();
    var reduced = new ErrorSum();
    int at = 0;
    var candidate = new float[Projection.INPUT];
    var projectedCandidate = new float[Projection.RANK];
    var expected = new float[Projection.RANK];
    for (int row = 0; row < plain.rows(); row++) {
      assertEquals(plain.width(row), Projection.INPUT);
      assertEquals(projected.width(row), Projection.RANK);
      var values = plain.values(row);
      assertEquals(projected.values(row), values);
      for (int a = 0; a < values.length; a++, at++) {
        scores.add(values[a], cpu.scores()[at]);
        plain.candidate(row, a, candidate);
        for (int k = 0; k < candidate.length; k++)
          vectors.add(candidate[k], cpu.vectors()[at * candidate.length + k]);
        projected.candidate(row, a, projectedCandidate);
        projection.apply(plain, row, a, candidate, expected);
        assertEquals(projectedCandidate, expected);
        projection.apply(reference, 0, at, candidate, expected);
        for (int k = 0; k < expected.length; k++) reduced.add(projectedCandidate[k], expected[k]);
      }
    }
    assertEquals(at, count);
    scores.check("scores");
    vectors.check("action vectors");
    reduced.check("projected action vectors");
  }

  private static final class ErrorSum {
    double error;
    double norm;

    void add(double actual, double target) {
      error += (actual - target) * (actual - target);
      norm += target * target;
    }

    void check(String name) {
      double relative = Math.sqrt(error / norm);
      assertTrue(relative <= .05, name + " relative RMS " + relative);
    }
  }

  @Test(groups = "gpu", dataProvider = "models")
  public void batchingOverlappingAndSelectingAMemberPreserveEveryBit(SmallModel model)
      throws Exception {
    var root = Files.createTempDirectory("collect-parallel");
    var checkpoint = new PolicyCheckpoint(root);
    var device = Device.gpu(0);
    try (var owner = Torch.cpu();
        var plans = new KernelPolicies(device, model.variant(), 2, 41);
        var resources = new Resources();
        var threads = Executors.newFixedThreadPool(4)) {
      model.save(root);
      var network = PrismNetwork.load(checkpoint.model(), owner);
      plans.read(checkpoint);
      for (int stream = 0; stream < 2; stream++) plans.publish(0, stream);
      var rows = words(model.decisions());
      var map = projection();
      // 1 本だけ入る計画に同じ重みを載せ、判断も 1 行ずつに分けて基準を作る。
      var engine = Torch.engine();
      var stream = resources.add(engine.newStream(device));
      var header = new SmallModel(model.variant(), SmallModel.published(1)).header();
      var single = new KernelLane(device, stream, header, 1, (PtNDManager) owner, resources);
      var weights = ByteBuffer.allocateDirect(single.weightBytes());
      for (int n = 0; n < network.networks(); n++) {
        network.write(n, weights);
        single.publish(0, weights);
        var plain = infer(single.ports(0).getFirst(), rows, null);
        var reduced = infer(single.ports(0).getFirst(), rows, map);
        var jobs = new ArrayList<Callable<Void>>();
        for (int lane = 0; lane < 2; lane++) {
          for (var port : plans.ports(0, lane, n)) {
            int shift = jobs.size();
            jobs.add(
                () -> {
                  var inputs = new long[83 - shift][];
                  var detailed = new boolean[inputs.length];
                  for (int i = 0; i < inputs.length; i++) {
                    inputs[i] = rows[(i + shift) % rows.length];
                    detailed[i] = i % 3 != 0;
                  }
                  var answers = new Answers();
                  for (int pass = 0; pass < 3; pass++) {
                    boolean project = pass == 1;
                    port.infer(inputs, detailed, project ? map : null, answers);
                    for (int i = 0; i < inputs.length; i++) {
                      same(
                          answers,
                          i,
                          project ? reduced : plain,
                          (i + shift) % rows.length,
                          detailed[i]);
                    }
                  }
                  return null;
                });
          }
        }
        for (var job : threads.invokeAll(jobs)) job.get();
      }
    } finally {
      DurableFiles.delete(root);
    }
  }

  private static void same(
      Answers actual, int row, Answers expected, int source, boolean detailed) {
    assertEquals(actual.values(row), expected.values(source));
    assertEquals(actual.width(row), detailed ? expected.width(source) : 0);
    if (!detailed) return;
    var a = new float[actual.width(row)];
    var b = new float[expected.width(source)];
    for (int i = 0; i < actual.values(row).length; i++) {
      actual.candidate(row, i, a);
      expected.candidate(source, i, b);
      assertEquals(a, b);
    }
  }

  @Test(groups = "gpu", dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void publishingIntoTheFreeSlotKeepsTheOtherPolicyIntact(Variant variant) throws Exception {
    var root = Files.createTempDirectory("collect-publish");
    try (var manager = Torch.cpu();
        var plans = new KernelPolicies(Device.gpu(0), variant, 1, 8);
        var workers = Executors.newSingleThreadExecutor()) {
      var model = new SmallModel(variant, SmallModel.published(2));
      var first = new PolicyCheckpoint(root.resolve("first"));
      var next = new PolicyCheckpoint(root.resolve("next"));
      model.save(first.directory());
      var fresh = PrismNetwork.of(model.header());
      fresh.freezeParameters(true);
      fresh.initialize(manager, 49);
      fresh.save(next.model());
      next.seal(2);
      var inputs = words(model.decisions());
      plans.read(first);
      plans.publish(0, 0);
      var port = plans.ports(0, 0, 1).getFirst();
      var previous = infer(port, inputs, null);
      var started = new CountDownLatch(1);
      var old =
          workers.submit(
              (Callable<Void>)
                  () -> {
                    started.countDown();
                    for (int i = 0; i < 32; i++) {
                      var result = infer(port, inputs, null);
                      for (int row = 0; row < inputs.length; row++)
                        same(result, row, previous, row, true);
                    }
                    return null;
                  });
      started.await();
      plans.read(next);
      plans.publish(1, 0);
      var current = infer(plans.ports(1, 0, 1).getFirst(), inputs, null);
      old.get();
      assertFalse(Arrays.equals(previous.values(0), current.values(0)));
      plans.publish(0, 0);
      var replaced = infer(port, inputs, null);
      for (int row = 0; row < inputs.length; row++) same(replaced, row, current, row, true);
    } finally {
      DurableFiles.delete(root);
    }
  }
}
