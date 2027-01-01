package com.epsilon.prism.model;

import static com.epsilon.mahjong.rules.Variant.TENHOU_4P;
import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import com.epsilon.agent.checkpoint.CheckpointFiles;
import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.base.torch.Torch;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.core.Greedy;
import com.epsilon.prism.inference.PolicyCheckpoint;
import com.epsilon.prism.inference.PrismPolicy;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import org.testng.annotations.Test;

public class PrismNetworkTest {

  @Test
  public void oneFourPlayerTransitionNetworkHasTheDeclaredParameterCount() {
    var shape = new PrismShape.V4(1, 2, 512, 1536, 256, 48);
    var network = PrismNetwork.of(new SmallModel(TENHOU_4P, shape).header());
    long count = 0;
    for (var parameter : network.getParameters().values()) count += parameter.getShape().size();
    assertEquals(count, 3_134_824L);
  }

  @Test(dataProvider = "models", dataProviderClass = SmallModel.class)
  public void writingFp32PreservesEveryActionValueBit(SmallModel model) throws IOException {
    Path root = Files.createTempDirectory("prism-fp32");
    Path directory = root.resolve("model");
    try (var manager = Torch.cpu()) {
      var network = model.create(manager);
      SmallModel.saveFp32(network, directory);
      var restored = PrismNetwork.load(directory, manager);
      assertEquals(restored.header(), network.header());
      var rows = model.decisions();
      for (int n = 0; n < model.shape().networks(); n++) {
        float[] before = scores(manager, network, rows, n, Precision.FLOAT32);
        float[] after = scores(manager, restored, rows, n, Precision.FLOAT32);
        assertEquals(after.length, before.length);
        for (int i = 0; i < before.length; i++) {
          assertEquals(Float.floatToRawIntBits(after[i]), Float.floatToRawIntBits(before[i]));
        }
      }
    } finally {
      DurableFiles.delete(root);
    }
  }

  @Test(dataProvider = "models", dataProviderClass = SmallModel.class)
  public void savingFp16RestoresFp32WeightsAndPreservesChoices(SmallModel model)
      throws IOException {
    Path root = Files.createTempDirectory("prism-fp16");
    Path directory = root.resolve("model");
    try (var manager = Torch.cpu()) {
      var network = model.create(manager);
      network.save(directory);
      try (var scope = manager.newSubManager()) {
        var stored = PrismNetwork.of(network.header());
        stored.read(directory, scope);
        for (var parameter : stored.getParameters().values()) {
          assertEquals(parameter.getArray().getDataType(), DataType.FLOAT16);
        }
      }
      var restored = PrismNetwork.load(directory, manager);
      assertEquals(restored.header(), network.header());
      for (var parameter : restored.getParameters().values()) {
        assertEquals(parameter.getArray().getDataType(), DataType.FLOAT32);
      }
      var rows = model.decisions();
      var reader = new Observation(model.variant());
      for (int n = 0; n < network.networks(); n++) {
        float[] before = scores(manager, network, rows, n, Precision.FLOAT32);
        float[] after = scores(manager, restored, rows, n, Precision.FLOAT32);
        assertFalse(Arrays.equals(before, after), "Expected rounding to FP16");
        int start = 0;
        for (int row = 0; row < rows.size(); row++) {
          int end = start + reader.bind(rows, row).legalActions();
          assertEquals(
              Greedy.argmax(Arrays.copyOfRange(after, start, end)),
              Greedy.argmax(Arrays.copyOfRange(before, start, end)),
              "network " + n + " row " + row);
          start = end;
        }
      }
    } finally {
      DurableFiles.delete(root);
    }
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void policyRoundsTheMeanOfIndependentNetworkValuesOnlyOnce(Variant variant)
      throws IOException {
    Path root = Files.createTempDirectory("prism-mean");
    try {
      for (int count : new int[] {1, 2, 3, 5}) {
        var model = new SmallModel(variant, SmallModel.v4(count));
        Path policy = root.resolve("networks-" + count);
        model.save(policy);
        try (var manager = Torch.cpu();
            var opened = PrismPolicy.open(policy, variant, SmallModel.CPU, null)) {
          var network = PrismNetwork.load(new PolicyCheckpoint(policy).model(), manager);
          assertEquals(network.networks(), count);
          var rows = model.decisions();
          var observation = new Observation(variant).bind(rows, 0);
          var single = new ObservationBatch(variant, observation.longs());
          single.add(observation);
          double[] sum = new double[observation.legalActions()];
          for (int n = 0; n < count; n++) {
            float[] values = scores(manager, network, single, n, Precision.FLOAT32);
            for (int i = 0; i < values.length; i++) sum[i] += values[i];
          }
          var actual = opened.evaluate(observation).values();
          assertEquals(actual.length, sum.length);
          for (int i = 0; i < sum.length; i++) {
            assertEquals(
                Float.floatToRawIntBits(actual[i]),
                Float.floatToRawIntBits((float) (sum[i] / count)));
          }
        }
      }
    } finally {
      DurableFiles.delete(root);
    }
  }

  @Test(dataProvider = "models", dataProviderClass = SmallModel.class)
  public void scoringLeavesNoTemporaryArraysOnTheModel(SmallModel model) {
    try (var manager = Torch.cpu()) {
      PrismNetwork network = model.create(manager);
      var rows = model.decisions();
      int arrays = manager.getManagedArrays().size();
      for (Precision precision : Precision.values()) {
        for (int pass = 0; pass < 2; pass++) {
          for (int n = 0; n < network.networks(); n++) {
            scores(manager, network, rows, n, precision);
            assertEquals(manager.getManagedArrays().size(), arrays, precision.name());
          }
        }
      }
    }
  }

  @Test
  public void savingReleasesTheTemporaryHalfPrecisionCopies() throws IOException {
    Path root = Files.createTempDirectory("prism-save");
    try (var manager = Torch.cpu()) {
      var network = new SmallModel(TENHOU_4P, SmallModel.v4(2)).create(manager);
      int arrays = manager.getManagedArrays().size();
      for (int version = 1; version <= 2; version++) {
        network.save(root.resolve("model-" + version));
        assertEquals(manager.getManagedArrays().size(), arrays);
      }
    } finally {
      DurableFiles.delete(root);
    }
  }

  @Test
  public void fp16OverflowPreventsPublication() throws IOException {
    Path root = Files.createTempDirectory("prism-overflow");
    try (var manager = Torch.cpu()) {
      var network = new SmallModel(TENHOU_4P, SmallModel.v4(1)).create(manager);
      var weight = network.getParameters().valueAt(0).getArray();
      float[] values = weight.toFloatArray();
      values[0] = 70_000;
      weight.set(values);
      Path directory = root.resolve("model");
      int arrays = manager.getManagedArrays().size();
      var error = expectThrows(IOException.class, () -> network.save(directory));
      assertTrue(error.getMessage().contains("Non-finite"), error.getMessage());
      assertFalse(Files.exists(directory));
      assertEquals(manager.getManagedArrays().size(), arrays);
      values[0] = 65_504;
      weight.set(values);
      network.save(directory);
      var loaded = PrismNetwork.load(directory, manager);
      assertEquals(loaded.getParameters().valueAt(0).getArray().toFloatArray()[0], 65_504f);
    } finally {
      DurableFiles.delete(root);
    }
  }

  @Test
  public void loadingRejectsNonFiniteWeights() throws IOException {
    Path root = Files.createTempDirectory("prism-finite");
    try (var manager = Torch.cpu()) {
      var network = new SmallModel(TENHOU_4P, SmallModel.V2).create(manager);
      var weight = network.getParameters().valueAt(0).getArray();
      float[] values = weight.toFloatArray();
      float[] invalidValues = {Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY};
      for (float invalid : invalidValues) {
        values[0] = invalid;
        weight.set(values);
        Path directory = root.resolve(Float.toString(invalid));
        CheckpointFiles.write(directory, network, network.header().json());
        var error = expectThrows(IOException.class, () -> PrismNetwork.load(directory, manager));
        assertTrue(error.getMessage().contains("Non-finite"), error.getMessage());
      }
    } finally {
      DurableFiles.delete(root);
    }
  }

  @Test
  public void integerWeightsAreRejectedBeforeConversionToFp32() throws IOException {
    Path root = Files.createTempDirectory("prism-type");
    try (var manager = Torch.cpu()) {
      for (var shape : List.of(SmallModel.V2, SmallModel.V3, SmallModel.v4(1))) {
        var network = new SmallModel(TENHOU_4P, shape).create(manager);
        var parameters = network.getParameters();
        parameters.valueAt(parameters.size() - 1).castArray(DataType.INT8);
        Path directory = root.resolve(shape.getClass().getSimpleName());
        CheckpointFiles.write(directory, network, network.header().json());
        int arrays = manager.getManagedArrays().size();
        var error = expectThrows(IOException.class, () -> PrismNetwork.load(directory, manager));
        assertTrue(error.getMessage().contains(DataType.INT8.toString()), error.getMessage());
        assertEquals(manager.getManagedArrays().size(), arrays);
      }
    } finally {
      DurableFiles.delete(root);
    }
  }

  @Test
  public void onlyACompleteLoadTransfersWeightsToTheCaller() throws IOException {
    Path root = Files.createTempDirectory("prism-load");
    try (var manager = Torch.cpu()) {
      new SmallModel(TENHOU_4P, SmallModel.v4(1)).save(root);
      Path directory = new PolicyCheckpoint(root).model();
      Path file = directory.resolve("weights.bin");
      byte[] weights = Files.readAllBytes(file);
      Files.write(file, Arrays.copyOf(weights, weights.length - 1));
      int arrays = manager.getManagedArrays().size();
      expectThrows(IOException.class, () -> PrismNetwork.load(directory, manager));
      assertEquals(manager.getManagedArrays().size(), arrays);
      Files.write(file, weights);
      var loaded = PrismNetwork.load(directory, manager);
      assertEquals(manager.getManagedArrays().size(), arrays + loaded.getParameters().size());
    } finally {
      DurableFiles.delete(root);
    }
  }

  @Test
  public void loadingRejectsWeightsWhoseShapeDisagreesWithTheHeader() throws IOException {
    Path root = Files.createTempDirectory("prism-shape");
    Path directory = root.resolve("model");
    try (var manager = Torch.cpu()) {
      new SmallModel(TENHOU_4P, SmallModel.V2).create(manager).save(directory);
      Path file = directory.resolve("model.json");
      var header = JsonParser.parseString(Files.readString(file)).getAsJsonObject();
      header.getAsJsonObject("shape").addProperty("hidden", 64);
      Files.writeString(file, header.toString());
      int arrays = manager.getManagedArrays().size();
      var failure = expectThrows(IOException.class, () -> PrismNetwork.load(directory, manager));
      assertEquals(manager.getManagedArrays().size(), arrays);
      assertTrue(failure.getMessage().contains("has shape"), failure.getMessage());
      assertTrue(failure.getMessage().contains("expected"), failure.getMessage());
    } finally {
      DurableFiles.delete(root);
    }
  }

  private static float[] scores(
      NDManager manager,
      PrismNetwork network,
      ObservationBatch rows,
      int index,
      Precision precision) {
    try (var mode = manager.getEngine().newInferenceMode();
        var scope = manager.newSubManager()) {
      var inputs = ModelBatch.stage(scope, network.header().format(), rows);
      float[] scores = network.scores(inputs, index, precision).toFloatArray();
      for (float score : scores) assertTrue(Float.isFinite(score));
      return scores;
    }
  }
}
