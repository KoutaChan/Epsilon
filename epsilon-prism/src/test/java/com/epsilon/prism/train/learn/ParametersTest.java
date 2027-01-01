package com.epsilon.prism.train.learn;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertTrue;

import ai.djl.ndarray.types.DataType;
import com.epsilon.agent.run.DurableFiles;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.base.torch.Torch;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.util.SeedMixer;
import com.epsilon.prism.core.Greedy;
import com.epsilon.prism.input.InputBlob.RowColumn;
import com.epsilon.prism.model.Context;
import com.epsilon.prism.model.NetworkInputs;
import com.epsilon.prism.model.PrismNetwork;
import com.epsilon.prism.model.SmallModel;
import com.epsilon.prism.model.Staging;
import java.io.IOException;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.List;
import java.util.stream.IntStream;
import org.testng.annotations.Test;

public class ParametersTest {
  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void headsStartWithSmallReadoutsAndZeroCorrections(Variant variant) {
    var shape = SmallModel.published(1);
    var layout = new Parameters(shape, shape.format(variant));
    var weights = layout.initial(41, 0).main();
    for (var tensor : layout.tensors()) {
      var name = tensor.name();
      if (!(name.startsWith("placement.")
          || name.startsWith("discardValue.")
          || name.startsWith("gates.")
          || name.startsWith("finish."))) continue;
      double target =
          switch (name) {
            case "placement.projection", "gates.output", "discardValue.output" -> .004;
            case "gates.residual", "discardValue.residual" -> .001;
            case "gates.hidden", "placement.hidden", "discardValue.hidden" -> 1.;
            default -> 0.;
          };
      int from = tensor.start();
      double square = 0;
      for (int i = from; i < from + tensor.size(); i++) {
        if (target == 0) assertEquals(weights[i], name.endsWith(".norm") ? 1f : 0f, name);
        square += (double) weights[i] * weights[i];
      }
      if (target == 0) continue;
      long inputs = target == 1 ? tensor.shape().get(1) : shape.hidden();
      assertEquals(Math.sqrt(square * inputs / tensor.size()), target, .15 * target, name);
    }
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void initialRankAxesGiveTheSlopeAndTheTwoEdgeCurvatures(Variant variant) {
    int seats = variant.seats();
    var start = TrainingModel.coefficients(seats);
    // 初めの順位分布は一様。softmax の微分を通した後の 3 軸で確かめる。
    for (int rank = 0; rank < seats; rank++) {
      assertEquals(start[rank], 0f);
      assertEquals(start[seats + rank] / seats, .18 * (seats - 1 - 2 * rank), 1e-6);
      double upper = rank == 1 ? -2 : rank < 3 ? 1 : 0;
      assertEquals(start[2 * seats + rank] / seats, upper, 1e-6);
      assertEquals(start[4 * seats - 1 - rank] / seats, upper, 1e-6);
    }
  }

  @Test
  public void learningRatesCombineTheLayerAndParameterFactors() {
    var rates = Examples.RATES;
    double trunk = rates.trunk();
    double candidate = rates.candidate();
    for (var name : List.of("attentionNorm", "qkv", "relation", "output")) {
      assertEquals(Parameters.rate("encoder0." + name, rates), rates.attention() * trunk);
    }
    for (var name : List.of("ffnNorm", "up", "down")) {
      assertEquals(Parameters.rate("encoder1." + name, rates), rates.ffn() * trunk);
    }
    assertEquals(
        Parameters.rate("encoder0.qkvBias", rates), rates.bias() * rates.attention() * trunk);
    assertEquals(Parameters.rate("encoder1.downBias", rates), rates.bias() * rates.ffn() * trunk);
    assertEquals(Parameters.rate("embedding.tableP", rates), rates.table() * trunk);
    assertEquals(Parameters.rate("candidate.table", rates), rates.table() * candidate);
    for (var key :
        List.of(
            "candidate.down",
            "candidate.tileEntry",
            "segments.ukeireRiver",
            "reread.codeValue",
            "product.down",
            "riverCost.seat")) {
      assertEquals(Parameters.rate(key, rates), candidate);
    }
    for (var key : List.of("board0.up", "river.near")) {
      assertEquals(Parameters.rate(key, rates), trunk);
    }
    assertEquals(Parameters.rate("river.nearBias", rates), rates.bias() * trunk);
    assertEquals(Parameters.rate("riverCost.seatBias", rates), rates.bias() * candidate);
    for (var name : List.of("placement.bias", "gates.outputBias", "discardValue.hiddenBias")) {
      assertEquals(Parameters.rate(name, rates), rates.bias() * rates.ranks());
    }
    assertEquals(Parameters.rate("finish.own", rates), rates.ranks());
    assertEquals(Parameters.rate("value.direct", rates), rates.actor());
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void sharedBiasAndSeparateQueryMeansMatchTheMatrixInputs(Variant variant) {
    var shape = SmallModel.published(1);
    var parameters = new Parameters(shape, shape.format(variant));
    var slots = parameters.slots();
    for (var name :
        List.of(
            "river.near",
            "riverCost.seat",
            "riverCost.board",
            "placement.hidden",
            "candidate.tileEntry",
            "candidate.project",
            "encoder0.qkv")) {
      var slot = slots.stream().filter(s -> s.name().equals(name)).findFirst().orElseThrow();
      String bias =
          switch (name) {
            case "placement.hidden" -> "placement.bias";
            case "candidate.tileEntry" -> "candidate.projectBias";
            default -> name + "Bias";
          };
      assertEquals(slot.offset(), parameters.get(bias).start());
      assertEquals(slot.inputs(), name.endsWith(".qkv") ? 2 : 1);
    }
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void exportingAllNetworksPreservesTheChoiceOfEachSeed(Variant variant) throws IOException {
    var shape = SmallModel.published(3);
    var header = new SmallModel(variant, shape).header();
    var layout = new Parameters(shape, header.format());
    var root = Files.createTempDirectory("trained-model");
    var directory = root.resolve("model");
    var rows = Examples.rows(variant);
    try (var cpu = Torch.cpu();
        var inputs =
            new TrainingInputs(
                cpu,
                header.format(),
                Examples.update(rows.size(), 32, 1),
                header.reward().utilities())) {
      var weights =
          IntStream.range(0, shape.networks()).mapToObj(k -> layout.initial(17, k)).toList();
      layout.write(directory, header, weights);
      var loaded = PrismNetwork.load(directory, cpu);
      assertEquals(loaded.header(), header);
      var selected =
          inputs
              .encode(rows, new boolean[rows.size()], new float[rows.size()], 0)
              .parts
              .getFirst()
              .input();
      var staging = new Staging();
      var columns = selected.columns();
      var batch = NetworkInputs.stage(selected.send(cpu), columns, staging);
      staging.send(cpu);
      for (int k = 0; k < shape.networks(); k++) {
        try (var scope = cpu.newSubManager()) {
          var original = new TrainingModel(shape, header.format());
          original.freezeParameters(true);
          original.initialize(scope, k == 0 ? 17 : SeedMixer.derive(17, 0x4d42, k));
          var play = original.network.getParameters().values();
          var copy = loaded.getChildren().valueAt(k).getParameters().values();
          assertEquals(copy.size(), play.size());
          for (int i = 0; i < copy.size(); i++) {
            var expected =
                play.get(i)
                    .getArray()
                    .toType(DataType.FLOAT16, true)
                    .toType(DataType.FLOAT32, false)
                    .toFloatArray();
            assertTrue(
                Arrays.equals(copy.get(i).getArray().toFloatArray(), expected),
                play.get(i).getName());
          }
          var before =
              original
                  .network
                  .evaluate(new Context(cpu, DataType.FLOAT32), batch)
                  .actions()
                  .toFloatArray();
          var after = loaded.scores(batch, k, Precision.FLOAT32).toFloatArray();
          assertFalse(Arrays.equals(before, after));
          for (int r = 0; r < rows.size(); r++) {
            int start = columns.row(r, RowColumn.FIRST_ACTION);
            int end = start + columns.row(r, RowColumn.ACTIONS);
            assertEquals(
                Greedy.argmax(Arrays.copyOfRange(after, start, end)),
                Greedy.argmax(Arrays.copyOfRange(before, start, end)),
                "network " + k + " row " + r);
          }
        }
      }
    } finally {
      DurableFiles.delete(root);
    }
  }
}
