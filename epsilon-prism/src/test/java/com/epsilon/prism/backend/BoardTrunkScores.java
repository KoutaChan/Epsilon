package com.epsilon.prism.backend;

import ai.djl.Device;
import ai.djl.ndarray.NDManager;
import ai.djl.training.ParameterStore;
import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.input.BatchPlan;
import com.epsilon.prism.input.HostInputs;
import com.epsilon.prism.input.InputBlob.Axis;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.InputSchema;
import com.epsilon.prism.model.EagerStages;
import com.epsilon.prism.model.PrismShape;
import com.epsilon.prism.play.PublishedPositions;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Locale;
import org.testng.Assert;

/** 両ルールの同じ固定局面で CPU の eager と GPU の全履歴のスコアを照合する。 */
public final class BoardTrunkScores {
  private BoardTrunkScores() {}

  private static HostInputs inputs(
      InputFormat format, ObservationBatch positions, int rows, BatchPlan.Capacity capacity) {
    HostInputs inputs = HostInputs.allocate(format, capacity, ByteBuffer::allocateDirect);
    Observation view = new Observation(format.variant());
    for (int r = 0; r < rows; r++) {
      Assert.assertEquals(inputs.plan().add(view.bind(positions, r % positions.size())), r);
    }
    inputs.plan().seal();
    var writer = format.writer();
    for (int r = 0; r < rows; r++)
      writer.write(view.bind(positions, r % positions.size()), inputs, r);
    return inputs;
  }

  /** 固定局面に対する相対 RMS と、任意の計時バッチの判断あたり時間を記録する。 */
  public static void verify(Variant variant, double baseline) {
    var positions = PublishedPositions.sample(variant);
    int timingRows = Integer.getInteger("prism.board.timingRows", 0);
    int rows = positions.size();
    var capacity = GpuCase.capacity(Math.max(rows, timingRows));
    try (NDManager cpu = NDManager.newBaseManager(Device.cpu())) {
      var model = PerturbedNetwork.of(cpu, InputSchema.of(variant), new PrismShape.V4(), 76);
      var format = model.format();
      var sample = inputs(format, positions, rows, GpuCase.capacity(rows));
      try (NativeLane hip = NativeLane.open(model, Device.gpu(0), capacity, 1)) {
        float[] eager =
            EagerStages.scores(
                model,
                new ParameterStore(cpu, false),
                EagerStages.inputs(cpu, sample.input()),
                Precision.BFLOAT16);
        float[] actual = hip.forward(sample.input());
        var diff = Diff.fp32(eager, actual);
        System.out.printf(
            Locale.ROOT,
            "BoardParity %s rows=%d actions=%d relativeRms=%.10f maxAbs=%.8f%n",
            variant,
            rows,
            actual.length,
            diff.relativeRms(),
            diff.maxAbs());
        if (timingRows > 0) measure(hip, inputs(format, positions, timingRows, capacity), variant);
        Assert.assertTrue(diff.relativeRms() <= 1.5 * baseline, diff.line(variant.name()));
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
    System.out.printf(
        Locale.ROOT,
        "BoardSpeed %s rows=%d iterations=%d eventsPerDecision=%.3f fullUs=%.4f%n",
        variant,
        rows,
        iterations,
        (double) host.plan().count(Axis.EVENT) / rows,
        elapsed / (1000.0 * rows * iterations));
  }
}
