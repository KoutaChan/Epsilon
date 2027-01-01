package com.epsilon.prism.train.learn;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import ai.djl.ndarray.NDManager;
import com.epsilon.base.torch.Torch;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.model.ModelHeader;
import com.epsilon.prism.model.SmallModel;
import com.epsilon.prism.train.run.StateFile;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.List;
import org.testng.annotations.Test;

public class TrainingStateTest {
  private static TrainingState state(NDManager owner, Parameters parameters, int seed) {
    var weights = parameters.initial(seed, 0);
    var flat = new FlatParameters(owner, weights.main());
    var axes =
        new GradientAxes(
            owner,
            parameters.slots(),
            parameters.rates(Examples.RATES),
            arrays -> new PlainAxes(flat.weights, flat.gradients, arrays));
    return new TrainingState(flat, axes, new ValueUpdate(owner, weights.value()));
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void weightsAndOptimizerSurviveAChangeOfRewards(Variant variant) throws IOException {
    var shape = SmallModel.published(1);
    var header = new SmallModel(variant, shape).header();
    var reward = header.reward();
    var changed =
        new ModelHeader(
            header.format(),
            shape,
            new RankReward(
                reward.unit(), reward.scale(), reward.ranks().stream().map(x -> x / 2).toList()));
    var parameters = new Parameters(shape, header.format());
    var file = Files.createTempFile("learn", ".bin");
    try (var cpu = Torch.cpu()) {
      var from = state(cpu, parameters, 1);
      from.axes().first.fillI(.25);
      from.axes().second.fillI(.5);
      StateFile.write(
          file,
          out -> {
            TrainingState.writeShape(out, header, 19);
            from.save(out);
          });
      var to = state(cpu, parameters, 2);
      StateFile.read(
          file,
          in -> {
            long time = TrainingState.readShape(in, changed);
            assertEquals(time, 19);
            to.restore(in, time);
          });
      assertEquals(to.axes().seen(), 19);
      assertTrue(Arrays.equals(from.weights().main(), to.weights().main()));
      assertTrue(Arrays.equals(from.weights().value(), to.weights().value()));
      assertTrue(Arrays.equals(from.axes().first.toFloatArray(), to.axes().first.toFloatArray()));
      assertTrue(Arrays.equals(from.axes().second.toFloatArray(), to.axes().second.toFloatArray()));
    } finally {
      Files.deleteIfExists(file);
    }
  }

  @Test
  public void incompatibleShapesAndCountsAreRejectedBeforeReadingWeights() throws IOException {
    var header = new SmallModel(Variant.TENHOU_4P, SmallModel.published(1)).header();
    var bytes = new ByteArrayOutputStream();
    TrainingState.writeShape(new DataOutputStream(bytes), header, 1);
    for (var other :
        List.of(
            new SmallModel(Variant.TENHOU_3P, SmallModel.published(1)),
            new SmallModel(Variant.TENHOU_4P, SmallModel.published(2)),
            new SmallModel(Variant.TENHOU_4P, SmallModel.v4(1)))) {
      var in = new DataInputStream(new ByteArrayInputStream(bytes.toByteArray()));
      expectThrows(IOException.class, () -> TrainingState.readShape(in, other.header()));
    }
  }

  @Test
  public void savingRejectsNonfiniteWeights() {
    try (var cpu = Torch.cpu()) {
      var weights = new float[ValueLayout.SIZE];
      weights[1] = Float.POSITIVE_INFINITY;
      var value = new ValueUpdate(cpu, weights);
      var bytes = new ByteArrayOutputStream();
      expectThrows(IOException.class, () -> value.save(new DataOutputStream(bytes)));
    }
  }

  @Test
  public void corruptValueWeightsAndMeasurementCountsAreRejected() throws IOException {
    try (var cpu = Torch.cpu()) {
      var value = new ValueUpdate(cpu, new float[ValueLayout.SIZE]);
      for (int measurements : new int[] {-1, 0, 2}) {
        var bytes = new ByteArrayOutputStream();
        var out = new DataOutputStream(bytes);
        out.writeLong(measurements);
        var weights = value.weights();
        weights[weights.length - 1] = Float.NaN;
        StateFile.writeFloats(out, weights);
        var in = new DataInputStream(new ByteArrayInputStream(bytes.toByteArray()));
        expectThrows(IOException.class, () -> value.restore(in, 1));
      }
    }
  }
}
