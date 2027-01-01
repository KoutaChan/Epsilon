package com.epsilon.prism.inference;

import static com.epsilon.mahjong.rules.Variant.TENHOU_3P;
import static com.epsilon.mahjong.rules.Variant.TENHOU_4P;
import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.policy.PolicyOptions;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.agent.runtime.Kernels;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.model.PrismShape;
import com.epsilon.prism.model.SmallModel;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import org.testng.annotations.AfterMethod;
import org.testng.annotations.BeforeMethod;
import org.testng.annotations.Test;

public class PrismPolicyTest {
  private static final PolicyOptions CPU =
      new PolicyOptions("cpu", Precision.FLOAT32, 8, Kernels.EAGER);

  private Path directory;

  @BeforeMethod
  public void prepare() throws IOException {
    directory = Files.createTempDirectory("prism-policy");
  }

  @AfterMethod(alwaysRun = true)
  public void cleanUp() throws IOException {
    DurableFiles.delete(directory);
  }

  @Test(dataProvider = "models", dataProviderClass = SmallModel.class)
  public void batchingPreservesTheMoveFromEachSingleEvaluation(SmallModel model) throws Exception {
    model.save(directory);
    var rows = model.decisions();
    try (var policy = PrismPolicy.open(directory, model.variant(), CPU, null)) {
      int[] singles = evaluate(policy, rows);
      assertEquals(choose(policy, rows), singles);
    }
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class, timeOut = 60_000)
  public void concurrentCallsOfDifferentSizesReturnTheirOwnChoices(Variant variant)
      throws Exception {
    var model = new SmallModel(variant, SmallModel.v4(3));
    model.save(directory);
    var rows = model.decisions();
    try (var policy = PrismPolicy.open(directory, variant, CPU, null);
        var threads = Executors.newVirtualThreadPerTaskExecutor()) {
      int[] expected = evaluate(policy, rows);
      var start = new CompletableFuture<Void>();
      var calls = new ArrayList<CompletableFuture<Void>>();
      for (int call = 0; call < 24; call++) {
        int size = call % rows.size() + 1;
        var part = new ObservationBatch(variant, 512);
        var reader = new Observation(variant);
        int[] choices = new int[size];
        for (int i = 0; i < size; i++) {
          int row = (call + 3 * i) % rows.size();
          part.add(reader.bind(rows, row));
          choices[i] = expected[row];
        }
        calls.add(start.thenRunAsync(() -> assertEquals(choose(policy, part), choices), threads));
      }
      start.complete(null);
      CompletableFuture.allOf(calls.toArray(CompletableFuture[]::new)).get(40, TimeUnit.SECONDS);
    }
  }

  @Test
  public void aVariantMismatchAtEitherEntryLeavesThePolicyUsable() throws IOException {
    var model = new SmallModel(TENHOU_3P, SmallModel.V3);
    model.save(directory);
    var wrong = new SmallModel(TENHOU_4P, SmallModel.V2).decisions();
    var mismatch =
        expectThrows(
            IllegalStateException.class, () -> PrismPolicy.open(directory, TENHOU_4P, CPU, null));
    assertTrue(mismatch.getMessage().contains("expected TENHOU_4P but found TENHOU_3P"));
    try (var policy = PrismPolicy.open(directory, TENHOU_3P, CPU, null)) {
      var observation = new Observation(TENHOU_4P).bind(wrong, 0);
      var failure =
          expectThrows(IllegalArgumentException.class, () -> policy.evaluate(observation));
      assertTrue(failure.getMessage().contains("expected TENHOU_3P but found TENHOU_4P"));
      for (int i = 0; i <= CoreShare.CORES; i++) {
        var attempt = policy.tryAcquire(0);
        assertTrue(attempt.acquired(), "Rejected batches must return their reservations");
        var rejected =
            expectThrows(
                IllegalArgumentException.class,
                () -> policy.choose(wrong, new int[wrong.size()], attempt.ingress()));
        assertEquals(rejected.getMessage(), failure.getMessage());
      }
      var rows = model.decisions();
      assertEquals(choose(policy, rows), evaluate(policy, rows));
    }
  }

  @Test
  public void requestingNativeOnCpuExplainsHowToRunTheModel() throws IOException {
    new SmallModel(TENHOU_4P, SmallModel.published(1)).save(directory);
    var options = new PolicyOptions("cpu", Precision.BFLOAT16, 8, Kernels.NATIVE);
    var failure =
        expectThrows(
            IllegalArgumentException.class,
            () -> PrismPolicy.open(directory, TENHOU_4P, options, null));
    assertTrue(failure.getMessage().contains("CPU"), failure.getMessage());
    assertTrue(failure.getMessage().contains("EAGER"), failure.getMessage());
  }

  @Test
  public void missingKernelsAreReportedBeforeOpeningTheDevice() throws IOException {
    var shape = new PrismShape.V2(256, 512, 256, 2);
    new SmallModel(TENHOU_3P, shape).save(directory);
    var options = new PolicyOptions("gpu0", Precision.BFLOAT16, 8, Kernels.NATIVE);
    var failure =
        expectThrows(
            IllegalArgumentException.class,
            () -> PrismPolicy.open(directory, TENHOU_3P, options, null));
    assertTrue(failure.getMessage().contains("TENHOU_3P"), failure.getMessage());
    assertTrue(failure.getMessage().contains("EAGER"), failure.getMessage());
  }

  @Test
  public void theReportedBatchLimitIsEnforcedAndRejectionsReleaseCapacity() throws IOException {
    var model = new SmallModel(TENHOU_4P, SmallModel.V2);
    model.save(directory);
    var full = model.decisions();
    var over = model.decisions();
    over.add(new Observation(TENHOU_4P).bind(full, 0));
    try (var policy = PrismPolicy.open(directory, TENHOU_4P, CPU, null)) {
      assertEquals(policy.maxBatch(0), full.size());
      for (int i = 0; i <= CoreShare.CORES; i++) {
        var attempt = policy.tryAcquire(0);
        assertTrue(attempt.acquired());
        expectThrows(
            IllegalArgumentException.class,
            () -> policy.choose(over, new int[over.size()], attempt.ingress()));
      }
      assertEquals(choose(policy, full), evaluate(policy, full));
    }
  }

  @Test
  public void openingAPolicyRequiresValidParametersEvenWithIntactWeights() throws IOException {
    new SmallModel(TENHOU_4P, SmallModel.V2).save(directory);
    Path file = directory.resolve(PolicyCheckpoint.POLICY);
    Files.delete(file);
    expectThrows(IOException.class, () -> PrismPolicy.open(directory, TENHOU_4P, CPU, null));
    for (String damaged :
        new String[] {
          "{",
          "[]",
          "{}",
          "{version:1}",
          "{\"version\":1}{}",
          "{\"version\":1,\"version\":2}",
          "{\"version\":null}",
          "{\"version\":\"1\"}",
          "{\"version\":-1}",
          "{\"version\":1.00000000000000001}",
          "{\"version\":2147483648}",
          "{\"version\":1,\"agariOrder\":null}",
          "{\"version\":1,\"agariOrder\":\"BAD\"}"
        }) {
      Files.writeString(file, damaged);
      var failure =
          expectThrows(IOException.class, () -> PrismPolicy.open(directory, TENHOU_4P, CPU, null));
      assertTrue(failure.getMessage().contains(PolicyCheckpoint.POLICY), damaged);
    }
  }

  @Test
  public void unreadableFilesNameTheDamagedFileAndCanBeReopenedAfterRepair() throws IOException {
    var model = new SmallModel(TENHOU_4P, SmallModel.v4(1));
    model.save(directory);
    var checkpoint = new PolicyCheckpoint(directory);
    for (String name : new String[] {"model.json", "weights.bin"}) {
      Path file = checkpoint.model().resolve(name);
      byte[] original = Files.readAllBytes(file);
      Files.write(file, new byte[0]);
      var failure =
          expectThrows(IOException.class, () -> PrismPolicy.open(directory, TENHOU_4P, CPU, null));
      assertTrue(String.valueOf(failure.getMessage()).contains(name), failure.toString());
      Files.write(file, original);
    }
    try (var policy = PrismPolicy.open(directory, TENHOU_4P, CPU, null)) {
      var rows = model.decisions();
      assertEquals(choose(policy, rows), evaluate(policy, rows));
    }
  }

  private static int[] evaluate(PrismPolicy policy, ObservationBatch rows) {
    var reader = new Observation(rows.variant());
    int[] choices = new int[rows.size()];
    for (int i = 0; i < rows.size(); i++) {
      choices[i] = policy.evaluate(reader.bind(rows, i)).greedy();
    }
    return choices;
  }

  private static int[] choose(PrismPolicy policy, ObservationBatch batch) {
    int[] chosen = new int[batch.size()];
    Arrays.fill(chosen, -1);
    var attempt = policy.tryAcquire(0);
    while (!attempt.acquired()) {
      attempt.available().join();
      attempt = policy.tryAcquire(0);
    }
    policy.choose(batch, chosen, attempt.ingress()).join();
    return chosen;
  }
}
