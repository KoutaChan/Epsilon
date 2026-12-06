package com.epsilon.prism.model;

import ai.djl.Device;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.training.ParameterStore;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.InputSchema.TileField;
import com.epsilon.prism.input.TileTokens;
import org.testng.Assert;
import org.testng.annotations.Test;

/** 四麻・三麻の盤の近傍和と、同じ重みを使う牌の移し方を確かめる。 */
public class BoardMixTest {
  @Test
  public void rawChannelsIncludeAllRelativeSeats() {
    for (Variant rule : Variant.values()) {
      InputFormat format = new PrismShape.V4().inputFormat(InputFormat.of(rule));
      int columns = format.tile().width();
      int[] data = new int[format.tiles() * columns];
      int north = format.tileTokens().token(Tiles.PEI);
      int offset = north * columns;
      data[offset + format.tile().column(TileField.HAND)] = 2;
      data[offset + format.tile().column(TileField.UNSEEN)] = 4;
      data[offset + format.tile().column(TileField.DORA)] = rule == Variant.TENHOU_3P ? 2 : 1;
      data[offset + format.tile().column(TileField.GREEN)] = 1;
      int[] melds = rule == Variant.TENHOU_3P ? new int[] {8, 17, 34} : new int[] {1, 2, 4, 3};
      int[] bits = rule == Variant.TENHOU_3P ? new int[] {1, 2, 3} : new int[] {0, 1, 2};
      float[] expected = new float[11 + 3 * rule.seats()];
      expected[0] =
          expected[1] = expected[4] = expected[5] = expected[6] = expected[7] = expected[10] = 1;
      expected[8] = 0.25f;
      for (int seat = 0; seat < melds.length; seat++) {
        data[offset + format.tile().column(TileField.MELDS, seat)] = melds[seat];
        int base = 11 + 3 * seat;
        for (int index = 0; index < bits.length; index++) {
          int bit = bits[index];
          expected[base + index] =
              bit == 3 ? (melds[seat] >>> bit) / 4f : (melds[seat] >>> bit) & 1;
        }
      }
      try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
        for (Precision precision : Precision.values()) {
          Context context =
              new Context(new ParameterStore(manager, false), manager, precision, false);
          NDArray nukiDora =
              format.tileTokens().nukiDoraToken() < 0
                  ? null
                  : manager.create(BoardMix.nukiDora(format.tileTokens()));
          NDArray raw =
              BoardMix.raw(
                  context,
                  format,
                  manager.create(data, new Shape(format.tiles(), columns)),
                  nukiDora);
          Assert.assertEquals(
              context.toFloat(raw.get(new NDIndex("0, {}", north))).toFloatArray(), expected);
        }
      }
    }
  }

  @Test
  public void neighborhoodsKeepSelfAndCountOnlyPresentTiles() {
    for (Variant variant : Variant.values()) {
      TileTokens tokens = TileTokens.of(variant);
      int[] masks = BoardLayout.memberships(tokens);
      for (int i = 0; i < tokens.count(); i++) {
        var suit = Tiles.Group.of(tokens.kind(i));
        int[] counts = new int[BoardLayout.Group.values().length];
        for (int j = 0; j < tokens.count(); j++) {
          int mask = masks[i * tokens.count() + j];
          for (int g = 0; g < counts.length; g++) counts[g] += mask >>> g & 1;
          Assert.assertEquals(mask & 1, i == j ? 1 : 0);
        }
        int q = tokens.kind(i);
        int rank = Tiles.number(q);
        boolean shortSuit = variant == Variant.TENHOU_3P && suit == Tiles.Group.MAN;
        int otherSuits = variant == Variant.TENHOU_3P && rank != 0 && rank != 8 ? 1 : 2;
        Assert.assertEquals(
            counts,
            new int[] {
              1,
              suit.suited() && !shortSuit && rank >= 1 ? 1 : 0,
              suit.suited() && !shortSuit && rank <= 7 ? 1 : 0,
              suit.suited() && !shortSuit && rank >= 2 ? 1 : 0,
              suit.suited() && !shortSuit && rank <= 6 ? 1 : 0,
              suit.suited() ? otherSuits : 0,
              suit.suited() ? (shortSuit ? 2 : 9) : 0,
              suit.suited() ? 0 : suit.size(),
              tokens.count(),
              suit.suited() && !shortSuit && rank >= 3 ? 1 : 0,
              suit.suited() && !shortSuit && rank <= 5 ? 1 : 0
            },
            variant + "/" + q);
      }
    }
  }

  @Test(dataProvider = "boardArms", dataProviderClass = ModelShapes.class)
  public void boardCommutesWithSuitSwapAndInteriorRankShift(PrismShape shape) {
    for (Variant variant : Variant.values()) {
      TileTokens tokens = TileTokens.of(variant);
      int tiles = tokens.count();
      try (var manager = NDManager.newBaseManager(Device.cpu())) {
        manager.getEngine().setRandomSeed(125);
        var stage = new BoardMix(shape, 0, variant);
        stage.initialize(manager, DataType.FLOAT32);
        NDArray groups =
            manager.create(
                BoardMix.adjacency(tokens), new Shape(tiles * BoardLayout.GROUPS, tiles));
        for (Precision precision : Precision.values()) {
          var ctx = new Context(new ParameterStore(manager, false), manager, precision, false);
          NDArray matrix = groups;
          float[][] output = new float[3][];
          for (int move = 0; move < output.length; move++) {
            int delta = move == 2 ? 3 : 0;
            float[] x = new float[tiles * shape.hidden()],
                raw = new float[tiles * BoardLayout.rawChannels(variant)];
            for (int group = 0; group < 2; group++) {
              int base = ((group == 0) != (move == 1)) ? Tiles.P1 : Tiles.S1;
              for (int rank = 1; rank <= 3; rank++) {
                int t = tokens.token(base + rank + delta);
                raw[t * BoardLayout.rawChannels(variant) + rank] = group + 1;
                x[t * shape.hidden() + group * 9 + rank] = rank;
              }
            }
            NDArray state = ctx.toCompute(manager.create(x, new Shape(1, tiles, shape.hidden())));
            NDArray facts =
                ctx.toCompute(
                    manager.create(raw, new Shape(1, tiles, BoardLayout.rawChannels(variant))));
            int q = tokens.token((move == 1 ? Tiles.S3 : Tiles.P3) + delta);
            NDArray result = stage.forward(ctx, state, facts, matrix).get(new NDIndex("0, {}", q));
            output[move] = ctx.toFloat(result).toFloatArray();
          }
          for (float value : output[0]) Assert.assertTrue(Float.isFinite(value));
          Assert.assertEquals(output[1], output[0], precision == Precision.FLOAT32 ? 1e-5f : 0f);
          Assert.assertEquals(output[2], output[0], precision == Precision.FLOAT32 ? 1e-5f : 0f);
          Assert.assertTrue(Math.abs(output[0][0]) > 1e-7f);
        }
      }
    }
  }
}
