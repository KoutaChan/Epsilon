package com.epsilon.prism.inference;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertNotEquals;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import ai.djl.Device;
import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.observe.ObservationWriter;
import com.epsilon.agent.policy.PolicyOptions;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.agent.runtime.DecisionInferenceIngress;
import com.epsilon.agent.runtime.Kernels;
import com.epsilon.agent.runtime.NetworkRuntime;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.Limits;
import com.epsilon.prism.TableWalk;
import com.epsilon.prism.inference.PolicyCheckpoint.AgariMode;
import com.epsilon.prism.input.BatchPlan;
import com.epsilon.prism.model.KernelDeclaration;
import com.epsilon.prism.model.SmallModel;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.TreeMap;
import java.util.concurrent.CompletableFuture;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** 専用のカーネルの答えを、同じモデルを PyTorch の演算で計算した答えと比べる。 */
public class KernelDeviceTest {

  private static final int ROWS = 96;
  private static final int[] EVENT_COUNTS = {0, 1, 15, 16, 17, 31, 32, 33};

  @Test
  public void outputHoldsEveryPartOfALargeRequest() {
    var header = new SmallModel(Variant.TENHOU_4P, SmallModel.published(3)).header();
    for (int rows : new int[] {4095, 4096, 4097, 10_000}) {
      int elements = KernelDevice.outputElements(header, rows);
      assertEquals(elements, rows * Limits.MAX_LEGAL_ACTIONS * 3);
      int remaining = rows;
      while (remaining > 0) {
        var part = BatchPlan.Capacity.of(header.format(), remaining);
        elements -= part.actions() * 3;
        assertTrue(elements >= 0);
        remaining -= part.rows();
      }
      assertEquals(elements, 0);
    }
    expectThrows(
        IllegalArgumentException.class,
        () -> KernelDevice.outputElements(header, Integer.MAX_VALUE));
  }

  @Test
  public void kernelsComputeOnlyInBf16() {
    expectThrows(
        IllegalArgumentException.class,
        () -> KernelDevice.open(Path.of("model"), Device.gpu(0), Precision.FLOAT32, 1, 1));
  }

  @DataProvider
  public Object[][] models() {
    var models = new ArrayList<Object[]>();
    for (Variant variant : Variant.values()) {
      for (int networks : new int[] {1, 2, 3}) {
        models.add(new Object[] {new SmallModel(variant, SmallModel.published(networks))});
      }
    }
    return models.toArray(new Object[0][]);
  }

  /** 乱数の重みでは値が小さく、BF16 の丸めの差が相対的に大きい。行や手の取り違えは、それよりずっと大きな差になる。 */
  @Test(groups = "gpu", dataProvider = "models")
  public void kernelsMatchTheOperationsOfPyTorch(SmallModel model) throws IOException {
    Path directory = Files.createTempDirectory("prism-kernels");
    try {
      model.save(directory);
      var rows = rows(model.variant());
      float[] expected = join(scores(directory, model.variant(), Kernels.EAGER, rows, 32));
      float[] actual = join(scores(directory, model.variant(), Kernels.NATIVE, rows, 32));
      assertEquals(actual.length, expected.length);
      double error = 0;
      double norm = 0;
      for (int i = 0; i < actual.length; i++) {
        double difference = (double) actual[i] - expected[i];
        error += difference * difference;
        norm += (double) expected[i] * expected[i];
      }
      double distance = Math.sqrt(error / norm);
      assertTrue(distance <= .05, "relative RMS " + distance);
    } finally {
      DurableFiles.delete(directory);
    }
  }

  /** 一緒に計算する局面が違っても、同じ局面の価値は同じビットになる。 */
  @Test(groups = "gpu", dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void valuesDoNotDependOnTheOtherRows(Variant variant) throws IOException {
    Path directory = Files.createTempDirectory("prism-kernels");
    try {
      new SmallModel(variant, SmallModel.published(2)).save(directory);
      var rows = rows(variant);
      var single = scores(directory, variant, Kernels.NATIVE, rows, 1);
      for (int together : new int[] {7, 32, ROWS}) {
        var batched = scores(directory, variant, Kernels.NATIVE, rows, together);
        for (int row = 0; row < rows.size(); row++) {
          assertEquals(
              bits(batched.get(row)), bits(single.get(row)), together + " rows, row " + row);
        }
      }
      assertNotEquals(bits(single.get(0)), bits(single.get(1)));
    } finally {
      DurableFiles.delete(directory);
    }
  }

  /** イベントがない局面も含め、行ごとの件数がタイルの幅に丸められずに渡る。 */
  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void kernelDeclarationKeepsExactEventCounts(Variant variant) {
    var format = SmallModel.published(1).format(variant);
    var plan = new BatchPlan(format, BatchPlan.Capacity.of(format, 1));
    var edges = eventRows(variant);
    var row = new Observation(variant);
    for (int i = 0; i < EVENT_COUNTS.length; i++) {
      plan.clear();
      assertEquals(plan.add(row.bind(edges, i)), 0);
      plan.seal();
      assertEquals(KernelDeclaration.counts(plan)[1], EVENT_COUNTS[i]);
    }
  }

  /** 河の長さが違う局面を繰り返し、端数のタイルを含む束の全ての手を 32 局面の束と比べる。 */
  @Test(groups = "gpu", dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void partialTilesPreserveEveryScoreBit(Variant variant) throws IOException {
    Path directory = Files.createTempDirectory("prism-tiles");
    try {
      new SmallModel(variant, SmallModel.published(1)).save(directory);
      var rows = eventRows(variant);
      var row = new Observation(variant);
      var options = new PolicyOptions("gpu0", Precision.BFLOAT16, 33, Kernels.NATIVE);
      var model = new PolicyCheckpoint(directory).model();
      try (var inference = GpuInference.open(model, Device.gpu(0), options, null)) {
        int[][] expected = new int[32][];
        for (int size : new int[] {32, 1, 2, 3, 4, 5, 15, 16, 17, 31, 33}) {
          var decisions = new ObservationBatch(variant, 1 << 14);
          for (int i = 0; i < size; i++) {
            int index = i % expected.length % rows.size();
            decisions.add(row.bind(rows, index));
          }
          var values = scores(inference, decisions);
          for (int i = 0; i < size; i++) {
            var actual = bits(values[i]);
            if (size == expected.length) expected[i] = actual;
            else assertEquals(actual, expected[i % expected.length], size + " rows, row " + i);
          }
        }
        // 束全体のイベント数も境界の前後にする。
        for (int i = 1; i < rows.size(); i++) {
          var single = new ObservationBatch(variant, 1 << 10);
          single.add(row.bind(rows, i));
          assertEquals(
              bits(scores(inference, single)[0]), expected[i], "events " + row.publicEvents());
        }
      }
    } finally {
      DurableFiles.delete(directory);
    }
  }

  /** 同じ補正コードを一斉に登録する時も、登録した行を再利用する時も、単独の局面と同じ値になる。 */
  @Test(groups = "gpu", dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void repeatedRowsShareOffsetsWithoutChangingScores(Variant variant) throws IOException {
    Path directory = Files.createTempDirectory("prism-offsets");
    try {
      new SmallModel(variant, SmallModel.published(1)).save(directory);
      var sample = new Observation(variant).bind(rows(variant), ROWS - 1);
      var single = new ObservationBatch(variant, 1 << 10);
      single.add(sample);
      int[] expected = bits(scores(directory, variant, Kernels.NATIVE, single, 1).getFirst());
      var repeated = new ObservationBatch(variant, 1 << 14);
      for (int i = 0; i < 33; i++) repeated.add(sample);
      var options = new PolicyOptions("gpu0", Precision.BFLOAT16, repeated.size(), Kernels.NATIVE);
      var model = new PolicyCheckpoint(directory).model();
      try (var inference = GpuInference.open(model, Device.gpu(0), options, null)) {
        for (int pass = 0; pass < 2; pass++) {
          for (var actual : scores(inference, repeated)) assertEquals(bits(actual), expected);
        }
      }
    } finally {
      DurableFiles.delete(directory);
    }
  }

  private static float[][] scores(GpuInference inference, ObservationBatch decisions) {
    int size = decisions.size();
    var request = new Request(decisions, new int[size], new float[size][], AgariMode.CERTIFIED);
    inference.answer(request, acquire(inference)).join();
    return request.values();
  }

  /** モデルを together 個ずつの要求で計算する。要求は、待たずに続けて出す。 */
  private static List<float[]> scores(
      Path directory, Variant variant, Kernels kernels, ObservationBatch rows, int together)
      throws IOException {
    var options = new PolicyOptions("gpu0", Precision.BFLOAT16, together, kernels);
    var requests = new ArrayList<Request>();
    var row = new Observation(variant);
    for (int first = 0; first < rows.size(); first += together) {
      var decisions = new ObservationBatch(variant, 1 << 12);
      for (int i = first; i < Math.min(first + together, rows.size()); i++) {
        decisions.add(row.bind(rows, i));
      }
      requests.add(
          new Request(
              decisions,
              new int[decisions.size()],
              new float[decisions.size()][],
              AgariMode.CERTIFIED));
    }
    try (var runtime = new NetworkRuntime(4, 2, 2);
        var inference =
            GpuInference.open(
                new PolicyCheckpoint(directory).model(), Device.gpu(0), options, runtime)) {
      var answers = new ArrayList<CompletableFuture<Void>>();
      for (Request request : requests) answers.add(inference.answer(request, acquire(inference)));
      answers.forEach(CompletableFuture::join);
    }
    var scores = new ArrayList<float[]>();
    for (Request request : requests) scores.addAll(Arrays.asList(request.values()));
    return scores;
  }

  private static DecisionInferenceIngress acquire(GpuInference inference) {
    while (true) {
      var attempt = inference.tryAcquire();
      if (attempt.acquired()) return attempt.ingress();
      attempt.available().join();
    }
  }

  /** 局の初めから終わりまでの、手番と応答の判断。 */
  private static ObservationBatch allRows(Variant variant) {
    var all = new ObservationBatch(variant, 1 << 14);
    var writer = new ObservationWriter(variant);
    for (var policy : TableWalk.Policy.values()) {
      new TableWalk(variant, policy)
          .run(
              91,
              1,
              (engine, slot) -> {
                var decisions = engine.decisions();
                if (decisions.legalCount(slot) > 1) {
                  writer.capture(engine.view(decisions.seat(slot)), decisions, slot, all);
                }
              });
    }
    return all;
  }

  /** 16 件と 32 件の境界と、実際に得た中で最も長い河。 */
  private static ObservationBatch eventRows(Variant variant) {
    var all = allRows(variant);
    var row = new Observation(variant);
    var first = new TreeMap<Integer, Integer>();
    for (int i = 0; i < all.size(); i++) first.putIfAbsent(row.bind(all, i).publicEvents(), i);
    var chosen = new ObservationBatch(variant, 1 << 12);
    for (int count : EVENT_COUNTS) {
      assertTrue(first.containsKey(count), "Missing event count " + count);
      chosen.add(row.bind(all, first.get(count)));
    }
    chosen.add(row.bind(all, first.lastEntry().getValue()));
    return chosen;
  }

  private static ObservationBatch rows(Variant variant) {
    var all = allRows(variant);
    var chosen = new ObservationBatch(variant, 1 << 14);
    var row = new Observation(variant);
    for (int i = 0; i < ROWS; i++) chosen.add(row.bind(all, i * all.size() / ROWS));
    return chosen;
  }

  private static int[] bits(float[] values) {
    int[] bits = new int[values.length];
    Arrays.setAll(bits, action -> Float.floatToRawIntBits(values[action]));
    return bits;
  }

  private static float[] join(List<float[]> rows) {
    float[] joined = new float[rows.stream().mapToInt(row -> row.length).sum()];
    int at = 0;
    for (float[] row : rows) {
      System.arraycopy(row, 0, joined, at, row.length);
      at += row.length;
    }
    return joined;
  }
}
