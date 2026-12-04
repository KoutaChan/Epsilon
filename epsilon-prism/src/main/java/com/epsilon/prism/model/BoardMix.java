package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Activation;
import ai.djl.nn.Parameter;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.rules.Vocabulary;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.InputSchema.TileField;
import com.epsilon.prism.input.TileTokens;
import com.epsilon.prism.model.BoardLayout.Weight;

/** 牌の状態を近傍ごとに足し、学習した射影で元の牌へ戻す。 */
final class BoardMix extends Module {
  private final Parameter norm, down, mix, up;
  private final double epsilon;

  BoardMix(PrismShape shape, int stage, Variant variant) {
    int hidden = shape.hidden();
    epsilon = shape.epsilon();
    norm = gain(Weight.NORM.parameter, hidden);
    down = weight(Weight.DOWN.parameter, new Shape(Weight.DOWN.dimensions(hidden, stage, variant)));
    mix = weight(Weight.MIX.parameter, new Shape(Weight.MIX.dimensions(hidden, stage, variant)));
    up = weight(Weight.UP.parameter, new Shape(Weight.UP.dimensions(hidden, stage, variant)));
  }

  /** 問いと組を行、キーを列にした和の行列を作る。 */
  static float[] adjacency(TileTokens tokens) {
    int tiles = tokens.count();
    int[] bits = BoardLayout.memberships(tokens);
    int groups = BoardLayout.Group.values().length;
    float[] result = new float[tiles * groups * tiles];
    for (int q = 0; q < tiles; q++) {
      for (int k = 0; k < tiles; k++) {
        int mask = bits[q * tiles + k];
        for (int g = 0; g < groups; g++) result[(q * groups + g) * tiles + k] = (mask >>> g) & 1;
      }
    }
    return result;
  }

  /** 抜きドラの牌だけを 1 にした印を作る（抜きドラのないルールでは全て 0）。 */
  static float[] nukiDora(TileTokens tokens) {
    float[] result = new float[tokens.count()];
    int north = tokens.nukiDoraToken();
    if (north >= 0) result[north] = 1;
    return result;
  }

  /**
   * 牌の入力の列から、盤の入口の段が読む生の値を作る。
   *
   * @param context 文脈
   * @param format 入力の形式
   * @param data 牌の入力の列 [行 × 牌, 列]
   * @param nukiDora 抜きドラの牌だけが 1 の印 [牌]（抜きドラのないルールでは null）
   * @return 生の値 [行, 牌, 生の値の数]（計算の型）
   */
  static NDArray raw(Context context, InputFormat format, NDArray data, NDArray nukiDora) {
    return context.scoped(
        scope -> {
          NDArray flat = data.toType(DataType.FLOAT32, false);
          NDArray hand = column(flat, format, TileField.HAND);
          NDArray unseen = column(flat, format, TileField.UNSEEN);
          NDArray dora = column(flat, format, TileField.DORA);
          int tiles = format.tiles();
          NDArray omote =
              nukiDora == null ? dora : dora.reshape(-1, tiles).sub(nukiDora).reshape(-1, 1);
          NDList channels = new NDList();
          thresholds(channels, hand);
          thresholds(channels, unseen);
          channels.add(omote.div(4));
          channels.add(column(flat, format, TileField.HAND_AKA));
          channels.add(column(flat, format, TileField.GREEN));
          var kinds = Vocabulary.of(BoardLayout.Meld.class, format.variant()).constants();
          for (int seat = 0; seat < format.seats(); seat++) {
            int col = format.tile().column(TileField.MELDS, seat);
            NDArray melds = flat.get(new NDIndex(":, {}:{}", col, col + 1));
            for (var kind : kinds) {
              NDArray value = melds.div(1 << kind.ordinal()).floor();
              channels.add(kind == BoardLayout.Meld.NUKI ? value.div(4) : value.mod(2));
            }
          }
          return scope
              .toCompute(NDArrays.concat(channels, 1))
              .reshape(-1, tiles, BoardLayout.rawChannels(format.variant()));
        },
        data,
        nukiDora);
  }

  private static NDArray column(NDArray data, InputFormat format, TileField field) {
    int col = format.tile().column(field);
    return data.get(new NDIndex(":, {}:{}", col, col + 1));
  }

  private static void thresholds(NDList channels, NDArray count) {
    for (int n = 1; n <= 4; n++) channels.add(count.gte(n).toType(DataType.FLOAT32, false));
  }

  NDArray forward(Context context, NDArray tiles, NDArray raw, NDArray adjacency) {
    return context.scoped(
        scope -> {
          NDArray learned = scope.linear(scope.norm(tiles, norm, epsilon), down, null);
          NDArray u = raw == null ? learned : raw.concat(learned, 2);
          NDArray sums =
              adjacency
                  .matMul(scope.toFloat(u))
                  .reshape(tiles.getShape().get(0), tiles.getShape().get(1), -1);
          NDArray mixed = scope.linear(scope.toCompute(sums), mix, null);
          return tiles.add(scope.linear(Activation.relu(mixed), up, null));
        },
        tiles,
        raw,
        adjacency);
  }
}
