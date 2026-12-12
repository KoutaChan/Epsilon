package com.epsilon.prism.backend;

import ai.djl.Device;
import ai.djl.ndarray.NDManager;
import ai.djl.training.ParameterStore;
import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.input.BatchPlan;
import com.epsilon.prism.input.HostBatch;
import com.epsilon.prism.input.HostInputs;
import com.epsilon.prism.input.InputBlob.Axis;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.InputSchema;
import com.epsilon.prism.model.EagerStages;
import com.epsilon.prism.model.PrismShape;
import com.epsilon.prism.play.PublishedPositions;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Locale;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.testng.Assert;

/** 両ルールの同じ固定局面で CPU の FP32 の eager と GPU の全履歴のスコアを照合する。 */
public final class BoardTrunkScores {
  private static final Logger log = LoggerFactory.getLogger(BoardTrunkScores.class);

  /**
   * 組み直すバッチの行の数。局・席・牌のトークンを 16 個ずつ受け持つブロックの最後が欠ける数と欠けない数、四人打ちでトークンが 4,096 個の
   * 前後になる数を含む。
   */
  private static final int[] BATCH_ROWS = {15, 16, 17, 105, 106};

  private BoardTrunkScores() {}

  private static HostInputs inputs(
      InputFormat format, ObservationBatch positions, int rows, BatchPlan.Capacity capacity) {
    return inputs(format, positions, 0, rows, capacity);
  }

  /** 固定局面を {@code first} 番目から順に繰り返して {@code rows} 行のバッチにする。 */
  private static HostInputs inputs(
      InputFormat format,
      ObservationBatch positions,
      int first,
      int rows,
      BatchPlan.Capacity capacity) {
    HostInputs inputs = HostInputs.allocate(format, capacity, ByteBuffer::allocateDirect);
    Observation view = new Observation(format.variant());
    for (int r = 0; r < rows; r++) {
      Assert.assertEquals(
          inputs.plan().add(view.bind(positions, (first + r) % positions.size())), r);
    }
    inputs.plan().seal();
    var writer = format.writer();
    for (int r = 0; r < rows; r++)
      writer.write(view.bind(positions, (first + r) % positions.size()), inputs, r);
    return inputs;
  }

  /** 固定局面のスコアが、バッチの行の数と行の位置に依らず、1 行だけのバッチとビット単位で同じことを確かめる。 */
  public static void verifyBatching(Variant variant, PrismShape shape) {
    var positions = PublishedPositions.sample(variant);
    var capacity = GpuCase.capacity(Arrays.stream(BATCH_ROWS).max().getAsInt());
    try (NDManager cpu = NDManager.newBaseManager(Device.cpu())) {
      var model = PerturbedNetwork.of(cpu, InputSchema.of(variant), shape, 76);
      var format = model.format();
      try (NativeLane hip = NativeLane.open(model, Device.gpu(0), capacity, 1)) {
        float[][] alone = new float[positions.size()][];
        for (int p = 0; p < alone.length; p++) {
          alone[p] = hip.forward(inputs(format, positions, p, 1, capacity).input());
        }
        for (int rows : BATCH_ROWS) {
          HostBatch host = inputs(format, positions, rows, rows, capacity).input();
          float[] scores = hip.forward(host);
          for (int r = 0; r < rows; r++) {
            int first = host.plan().firstAction(r);
            float[] row = Arrays.copyOfRange(scores, first, first + host.plan().actions(r));
            Assert.assertTrue(
                HipParity.bitwiseEqual(row, alone[(rows + r) % alone.length]),
                variant + " " + shape + " row " + r + " of " + rows);
          }
        }
      }
    }
  }

  /**
   * 固定局面の GPU のスコアを CPU の FP32 の eager のスコアと比べ、相対 RMS が基準の 1.5 倍以下であることを確かめる。任意の計時バッチの
   * 判断あたり時間も記録する。
   *
   * @param baseline この形と固定局面で測った、CPU の FP32 に対する相対 RMS
   */
  public static void verify(Variant variant, PrismShape shape, double baseline) {
    var positions = PublishedPositions.sample(variant);
    int timingRows = Integer.getInteger("prism.board.timingRows", 0);
    int rows = positions.size();
    var capacity = GpuCase.capacity(Math.max(rows, timingRows));
    try (NDManager cpu = NDManager.newBaseManager(Device.cpu())) {
      var model = PerturbedNetwork.of(cpu, InputSchema.of(variant), shape, 76);
      var format = model.format();
      var sample = inputs(format, positions, rows, GpuCase.capacity(rows));
      try (NativeLane hip = NativeLane.open(model, Device.gpu(0), capacity, 1)) {
        float[] eager =
            EagerStages.scores(
                model,
                new ParameterStore(cpu, false),
                EagerStages.inputs(cpu, sample.input()),
                Precision.FLOAT32);
        float[] actual = hip.forward(sample.input());
        var diff = Diff.fp32(eager, actual);
        log.info(
            String.format(
                Locale.ROOT,
                "BoardParity %s rows=%d actions=%d relativeRms=%.10f maxAbs=%.8f",
                variant,
                rows,
                actual.length,
                diff.relativeRms(),
                diff.maxAbs()));
        if (timingRows > 0) measure(hip, inputs(format, positions, timingRows, capacity), variant);
        Assert.assertTrue(
            diff.relativeRms() <= 1.5 * baseline, diff.line(variant.name() + " " + shape));
      }
    }
  }

  private static void measure(NativeLane hip, HostInputs inputs, Variant variant) {
    var host = inputs.input();
    int rows = host.plan().rows(), iterations = 32;
    var out =
        ByteBuffer.allocateDirect(host.plan().count(Axis.ACTION) * Float.BYTES)
            .order(ByteOrder.LITTLE_ENDIAN);
    long elapsed = 0;
    for (int i = -4; i < iterations; i++) {
      long start = System.nanoTime();
      hip.submit(host, out);
      hip.synchronize();
      if (i >= 0) elapsed += System.nanoTime() - start;
    }
    log.info(
        String.format(
            Locale.ROOT,
            "BoardSpeed %s rows=%d iterations=%d eventsPerDecision=%.3f fullUs=%.4f",
            variant,
            rows,
            iterations,
            (double) host.plan().count(Axis.EVENT) / rows,
            elapsed / (1000.0 * rows * iterations)));
  }
}
