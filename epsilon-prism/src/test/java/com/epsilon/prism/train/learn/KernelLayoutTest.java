package com.epsilon.prism.train.learn;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;

import ai.djl.ndarray.types.Shape;
import com.epsilon.base.torch.Torch;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.model.BoardFacts;
import com.epsilon.prism.model.KernelDeclaration;
import com.epsilon.prism.model.PrismShape;
import com.epsilon.prism.model.SmallModel;
import com.epsilon.prism.model.TileNeighborhood;
import com.epsilon.prism.train.compare.Finish;
import java.util.Arrays;
import org.testng.annotations.Test;

public class KernelLayoutTest {
  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void forwardAndMirroredSetsExpandToTheSameTilePairs(Variant variant) {
    var format = SmallModel.published(1).format(variant);
    var sets = BoardSets.of(format.tileTokens());
    var bits = TileNeighborhood.memberships(format.tileTokens());
    for (int tile = 0; tile < format.tiles(); tile++) {
      for (int group = 0; group < TileNeighborhood.COUNT; group++) {
        long forward = sets.members()[sets.indices()[tile * TileNeighborhood.COUNT + group]];
        for (int key = 0; key < format.tiles(); key++) {
          long reverse = sets.members()[sets.mirrored()[key * TileNeighborhood.COUNT + group]];
          assertEquals((forward >>> key) & 1, (reverse >>> tile) & 1);
          assertEquals((forward >>> key) & 1, (bits[tile * format.tiles() + key] >>> group) & 1);
        }
      }
    }
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void matricesAndVectorsOccupyTheDeclaredKernelFields(Variant variant) {
    for (int depth = 2; depth <= 4; depth++) {
      try (var cpu = Torch.cpu()) {
        var shape = new PrismShape.V4(1, depth, 128, 128, 128, KernelDeclaration.RIVER);
        var format = shape.format(variant);
        var parameters = new Parameters(shape, format);
        var slots = parameters.slots();
        int total =
            slots.stream()
                .filter(slot -> slot.offset() >= 0)
                .mapToInt(slot -> slot.inputs() * slot.columns())
                .sum();
        var flat = new FlatParameters(cpu, new float[parameters.size()]);
        var fields =
            KernelParameters.of(
                shape,
                format,
                parameters,
                flat,
                slots,
                cpu.zeros(new Shape(total)),
                (array, type) -> array.size());
        assertEquals(fields.trunk().length, 274);
        assertEquals(fields.transitions().length, 122);
        assertEquals(fields.heads().length, 58);
        int start =
            parameters
                .get("segments." + format.candidateCodes().slots().getFirst().parameter())
                .start();
        for (var slot : format.candidateCodes().slots()) {
          var tensor = parameters.get("segments." + slot.parameter());
          assertEquals(tensor.start(), start + slot.firstRow() * 2 * shape.attention());
        }
        for (var tensor : parameters.tensors()) {
          if (tensor.size() % 8 == 0) assertEquals(tensor.start() % 8, 0, tensor.name());
        }
      }
    }
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void declarationsUseTheSelectedRulesAndActualBatchCounts(Variant variant) {
    var shape = SmallModel.published(1);
    var header = new SmallModel(variant, shape).header();
    var format = header.format();
    var rows = Examples.rows(variant);
    var sets = BoardSets.of(format.tileTokens());
    var shapes = new KernelShapes(shape, format, sets);
    try (var cpu = Torch.cpu();
        var source =
            new TrainingInputs(
                cpu, format, Examples.update(rows.size(), 32, 1), header.reward().utilities())) {
      var step = source.encode(rows, new boolean[rows.size()], new float[rows.size()], .1);
      var batch = source.send(cpu, step).getFirst();
      var inputs =
          new KernelInputs(cpu, format, sets, (array, type) -> array == null ? 0 : array.size());
      var data = cpu.ones(new Shape(1));
      assertEquals(inputs.trunk(batch, data, data).length, 19);
      assertEquals(inputs.transitions(batch.input(), data, data, data).length, 8);
      assertEquals(inputs.heads(batch, data, data, data).length, 13);
      var trunk = shapes.trunk(batch);
      var moves = shapes.transitions(batch.index());
      var heads = shapes.heads(batch.index());
      assertEquals(trunk.length, 452);
      assertEquals(trunk[1], format.fixedTokens());
      assertEquals(trunk[9], 0);
      assertEquals(trunk[15], sets.members().length);
      assertEquals(trunk[16], BoardFacts.count(variant));
      assertEquals(moves.length, 101);
      assertEquals(moves[0], batch.input().transitions());
      assertEquals(moves[3], format.tiles());
      assertEquals(moves[78], format.candidateCodes().codeWidth());
      assertEquals(moves[99], shape.product());
      assertEquals(moves[100], shape.river());
      assertEquals(heads.length, 14);
      assertEquals(Arrays.copyOfRange(heads, 11, 14), Finish.of(variant).classes());
      var objective = shapes.objective(Examples.OBJECTIVE, .1, true);
      assertEquals(objective.length, 6 + 4 * variant.seats());
      assertEquals(objective[4], (float) Examples.OBJECTIVE.finishFade());
      assertTrue(batch.index().moved >= batch.index().compared);
    }
  }
}
