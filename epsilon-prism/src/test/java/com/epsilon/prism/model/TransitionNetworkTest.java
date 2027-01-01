package com.epsilon.prism.model;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.base.torch.Torch;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.prism.input.InputSchema.RelationAttribute;
import org.testng.annotations.Test;

/** 盤と積の段の重みを絞り、各出力を牌や席の値から直接求める。 */
public class TransitionNetworkTest {

  private static final PrismShape.V4 SHAPE = SmallModel.v4(1);

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void boardSumsPresentNeighborsWithoutCrossingSuitBoundaries(Variant variant) {
    var format = SHAPE.format(variant);
    var tiles = format.tileTokens();
    try (var manager = Torch.cpu()) {
      var board = new BoardMix(SHAPE, format, 1);
      zero(manager, board);
      // 近傍ごとに別の出力へ、第 1 列の事実の和をそのまま通す。
      for (int group = 0; group < TileNeighborhood.COUNT; group++) {
        unit(board, "mix", group, group * BoardMix.CHANNELS);
        unit(board, "up", group, group);
      }
      var rows = new SmallModel(variant, SHAPE).decisions();
      var first = new ObservationBatch(variant, rows.longs(0));
      first.add(new Observation(variant).bind(rows, 0));
      var inputs = ModelBatch.stage(manager, format, first);
      var tokens = manager.zeros(new Shape(1, inputs.index().tokens(), SHAPE.hidden()));
      var facts = manager.zeros(new Shape(1, format.tiles(), 1));
      int[] kinds = {
        Tiles.P1, Tiles.P4, Tiles.P6, Tiles.S4, Tiles.M1, Tiles.M9, Tiles.TON, Tiles.NAN, Tiles.HAKU
      };
      for (int i = 0; i < kinds.length; i++) {
        facts.set(new NDIndex(0, tiles.token(kinds[i]), 0), i + 1);
      }
      var context = new Context(manager, DataType.FLOAT32);
      NDArray output = board.forward(context, inputs, tokens, facts);
      int start = TokenType.TILE.first(format);
      int four = start + tiles.token(Tiles.P4);
      int one = start + tiles.token(Tiles.M1);
      int east = start + tiles.token(Tiles.TON);
      assertEquals(output.getFloat(0, four, TileNeighborhood.SELF.ordinal()), 2f);
      assertEquals(output.getFloat(0, four, TileNeighborhood.LEFT_THREE.ordinal()), 1f);
      assertEquals(output.getFloat(0, four, TileNeighborhood.RIGHT_TWO.ordinal()), 3f);
      assertEquals(output.getFloat(0, four, TileNeighborhood.OTHER_SUITS_SAME_RANK.ordinal()), 4f);
      assertEquals(output.getFloat(0, four, TileNeighborhood.WHOLE_SUIT.ordinal()), 6f);
      assertEquals(output.getFloat(0, one, TileNeighborhood.WHOLE_SUIT.ordinal()), 11f);
      assertEquals(output.getFloat(0, one, TileNeighborhood.RIGHT_ONE.ordinal()), 0f);
      assertEquals(output.getFloat(0, east, TileNeighborhood.HONOR_FAMILY.ordinal()), 15f);
      assertEquals(output.getFloat(0, east, TileNeighborhood.ALL.ordinal()), 45f);
      int pin = start + tiles.token(Tiles.P1);
      assertEquals(output.getFloat(0, pin, TileNeighborhood.LEFT_ONE.ordinal()), 0f);
    }
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void theRiverCountsOnlyTheMatchingOpponentAndTile(Variant variant) {
    var format = SHAPE.format(variant);
    try (var manager = Torch.cpu()) {
      var river = new RiverReader(SHAPE, format);
      zero(manager, river);
      unit(river, "entryBias", 0);
      int stride = RiverReader.EVENT + RiverReader.TILE;
      unit(river, "near", 0, TileNeighborhood.SELF.ordinal() * stride);
      var rows = new SmallModel(variant, SHAPE).decisions();
      var inputs = ModelBatch.stage(manager, format, rows);
      var tokens = manager.zeros(new Shape(rows.size(), inputs.index().tokens(), SHAPE.hidden()));
      var cells = river.read(new Context(manager, DataType.FLOAT32), inputs, tokens);
      var owners = inputs.relation(RelationAttribute.OWNER, 0);
      var tiles = inputs.relation(RelationAttribute.TILE, 0);
      int events = 0;
      for (int row = 0; row < rows.size(); row++) {
        int[][] counts = new int[variant.seats() - 1][format.tiles()];
        for (int event = format.fixedTokens(); event < inputs.index().tokens(); event++) {
          int owner = owners.getInt(row, event);
          if (owner <= 1) continue; // 0 は席なし、1 は自分
          counts[owner - 2][tiles.getInt(row, event) - 1]++;
          events++;
        }
        for (int seat = 0; seat < counts.length; seat++) {
          for (int tile = 0; tile < format.tiles(); tile++) {
            // 盤の列は色を並べ替えた順で、関係の属性には元の牌の番号が入る。
            int original = tiles.getInt(row, TokenType.TILE.first(format) + tile) - 1;
            double expected = silu(counts[seat][original] * silu(1));
            assertEquals(cells.getFloat(row, seat, tile, 0), (float) expected, 1e-6f);
          }
        }
      }
      assertTrue(events > 0);
    }
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void eachTransitionAddsTheScaledProductsOfItsOwnRowsOpponents(Variant variant) {
    var format = SHAPE.format(variant);
    try (var manager = Torch.cpu()) {
      var product = new StateProduct(SHAPE, format, 1);
      zero(manager, product);
      unit(product, "upBias", 0);
      unit(product, "state", 0, 0);
      unit(product, "state", 0, SHAPE.hidden());
      unit(product, "seat", 0, 0);
      unit(product, "seat", 1, 1);
      unit(product, "down", 0, 0);
      var rows = new SmallModel(variant, SHAPE).decisions();
      var inputs = ModelBatch.stage(manager, format, rows);
      var states = manager.zeros(new Shape(rows.size(), format.fixedTokens(), SHAPE.hidden()));
      double[] expected = new double[rows.size()];
      int others = variant.seats() - 1;
      for (int row = 0; row < rows.size(); row++) {
        states.set(new NDIndex(row, 0, 0), row);
        states.set(new NDIndex(row, 1, 0), -2);
        for (int seat = 1; seat <= others; seat++) {
          states.set(new NDIndex(row, 1 + seat, 0), seat);
          states.set(new NDIndex(row, 1 + seat, 1), -seat);
          expected[row] += silu(1 + seat) * (row - 2 - seat);
        }
      }
      int[] rowOf = inputs.index().transitionRows().toIntArray();
      var transitions = manager.ones(new Shape(rowOf.length, SHAPE.hidden()));
      var context = new Context(manager, DataType.FLOAT32);
      var result = product.add(context, inputs, transitions, states);
      for (int i = 0; i < rowOf.length; i++) {
        double value = 1 + expected[rowOf[i]] / Math.sqrt(others);
        assertEquals(result.getFloat(i, 0), (float) value, 1e-5f);
        assertEquals(result.getFloat(i, 1), 1f);
      }
    }
  }

  private static double silu(double x) {
    return x / (1 + Math.exp(-x));
  }

  private static void zero(NDManager manager, Module layer) {
    layer.freezeParameters(true);
    for (var parameter : layer.getParameters().values()) {
      parameter.setInitializer((owner, shape, type) -> owner.zeros(shape, type));
    }
    layer.initialize(manager, DataType.FLOAT32);
  }

  private static void unit(Module layer, String name, long... indices) {
    layer.getParameters().get(name).getArray().set(new NDIndex(indices), 1);
  }
}
