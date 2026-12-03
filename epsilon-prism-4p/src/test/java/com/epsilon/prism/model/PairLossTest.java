package com.epsilon.prism.model;

import ai.djl.Device;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.training.GradientCollector;
import com.epsilon.prism.auxiliary.OutcomeCodec;
import com.epsilon.prism.core.DecisionClass;
import com.epsilon.prism.rows.Row;
import java.util.List;
import org.testng.Assert;
import org.testng.annotations.Test;

public class PairLossTest {
  private static final Shape SHAPE = new Shape(4, 4);
  private static final Row STAR_ROW =
      new Row(
          1,
          1,
          DecisionClass.CALL,
          Row.Purpose.TRAIN,
          Row.Source.MAIN,
          3,
          new float[] {0.2f, Float.NaN, -0.12f, 0.31f},
          new float[4],
          0b1101,
          -1,
          Float.NaN,
          Float.NaN,
          -1,
          new float[0],
          new long[4 * OutcomeCodec.WORDS],
          new long[0],
          new long[0]);
  private static final List<ValueLabel> LABELS =
      List.of(
          new ValueLabel(STAR_ROW.values(), 0.01f, 1.5f),
          new ValueLabel(new float[] {0.12f, -0.31f, 0.05f}, 0.02f, 0.7f),
          new ValueLabel(new float[] {Float.NaN, 0.1f}, 0.01f, 2f),
          new ValueLabel(new float[] {Float.NaN}, 0.02f, 1f));
  private static final float[] SCORES = {
    -0.021f, 1000f, 0.012f, 0.012f, -5f, 0f, 4f, 0f,
    0.3f, 0.1f, 0f, 0f, 0f, 0f, 0f, 0f
  };

  private record Result(float value, float[] gradient) {}

  private static Result result(PairLoss pair) {
    try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
      NDArray scores = manager.create(SCORES, SHAPE);
      scores.setRequiresGradient(true);
      Outputs outputs =
          new Outputs(
              scores,
              scores.onesLike(),
              new int[] {4, 3, 2, 1},
              new boolean[(int) SHAPE.size()],
              null);
      LossInputs inputs = LossInputs.of(manager, outputs, LABELS, null, null);
      try (GradientCollector collector = manager.getEngine().newGradientCollector()) {
        NDArray loss =
            new PrismLoss(AuxiliaryLoss.standard()).total(outputs, inputs, 1f, 2, 1f, pair, true);
        collector.backward(loss);
        return new Result(loss.getFloat(), scores.getGradient().toFloatArray());
      }
    }
  }

  @Test
  public void baseMatchesThePrismGradient() {
    Result prism = result(null);
    Result base = result(new PairLoss(PairLoss.ClassWeight.INVERSE_LAMBDA));
    Assert.assertEquals(base.value(), prism.value());
    for (int a = 0; a < SCORES.length; a++) {
      Assert.assertEquals(base.gradient()[a], prism.gradient()[a], 2e-5f, "action " + a);
    }
  }

  @Test
  public void uniformClassWeightsRemoveOnlyTheInverseTemperature() {
    Result prism = result(null);
    Result uniform = result(PairLoss.objective(PairLoss.ClassWeight.UNIFORM));
    Assert.assertEquals(uniform.value(), prism.value());
    for (int row = 0; row < LABELS.size(); row++) {
      for (int a = 0; a < SHAPE.get(1); a++) {
        int position = row * (int) SHAPE.get(1) + a;
        Assert.assertEquals(
            uniform.gradient()[position],
            prism.gradient()[position] * LABELS.get(row).lambda(),
            1e-6f,
            "action " + position);
      }
    }
  }
}
