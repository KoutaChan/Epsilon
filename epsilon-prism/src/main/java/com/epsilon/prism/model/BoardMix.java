package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.nn.Activation;
import ai.djl.nn.Parameter;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.TileTokens;
import java.util.Arrays;

/**
 * 牌の状態を近傍の組（{@link TileNeighborhood}）ごとに足し、元の牌へ戻す盤の段。
 *
 * <pre>
 * u_t  = [事実; W_d·N(y_t)]                     事実（{@link BoardFacts}）は入口の段だけが読む
 * y_t += W_u·relu(W_m·[Σ_{s ∈ G_1(t)} u_s; Σ_{s ∈ G_2(t)} u_s; …])
 * </pre>
 *
 * <p>和は FP32 で取り、1 回丸める。
 */
public final class BoardMix extends Module {

  /** 牌ごとに足す値 u の数。 */
  public static final int CHANNELS = 64;

  private final int tiles;
  private final int firstTile;
  private final double epsilon;
  private final Parameter norm;
  private final Parameter down;
  private final Parameter mix;
  private final Parameter up;

  /**
   * @param facts 入口の段が読む事実の数。ほかの段では 0
   */
  BoardMix(PrismShape shape, InputFormat format, int facts) {
    tiles = format.tiles();
    firstTile = TokenType.TILE.first(format);
    epsilon = shape.epsilon();
    int hidden = shape.hidden();
    norm = gain("norm", hidden);
    down = weight("down", CHANNELS - facts, hidden);
    mix = weight("mix", CHANNELS, .5, mixScales(format.tileTokens()));
    up = weight("up", hidden, CHANNELS, .25);
  }

  /**
   * 和を混ぜる重みの、列ごとの倍率。組に入る牌の平均の数の逆数。
   *
   * <p>多くの牌の和は、どの局面でもほとんど同じ大きな値になり、牌ごとの違いを埋もれさせる。倍率を掛ける前の値を座標にして学ぶと、どの組の重みも同じ速さで進む。
   */
  public static float[] mixScales(TileTokens tokens) {
    float[] scales = new float[TileNeighborhood.COUNT * CHANNELS];
    for (TileNeighborhood group : TileNeighborhood.values()) {
      int first = group.ordinal() * CHANNELS;
      Arrays.fill(scales, first, first + CHANNELS, 1 / TileNeighborhood.averageSize(tokens, group));
    }
    return scales;
  }

  /**
   * 牌の状態を更新する。
   *
   * @param tokens 全てのトークン [行, S, H]（計算の型）
   * @param facts 牌ごとの事実 [行, 牌, 事実]。入口の段でなければ null
   * @return 牌だけを更新したトークン [行, S, H]
   */
  NDArray forward(Context context, NetworkInputs inputs, NDArray tokens, NDArray facts) {
    NDArray sums = inputs.index().neighborSums();
    return context.scoped(
        scope -> {
          NDArray states = Context.span(tokens, firstTile, firstTile + tiles);
          NDArray values = scope.linear(scope.norm(states, norm, epsilon), down, null);
          if (facts != null) values = facts.concat(values, 2);
          NDArray gathered =
              sums.matMul(scope.toFloat(values)).reshape(inputs.index().rows(), tiles, -1);
          NDArray mixed = Activation.relu(scope.linear(scope.toCompute(gathered), mix, null));
          NDArray updated = states.add(scope.linear(mixed, up, null));
          return Context.replace(tokens, firstTile, firstTile + tiles, updated);
        },
        tokens,
        facts,
        sums);
  }

  void write(WeightWriter out) {
    out.vector(norm);
    out.matrix(down);
    out.matrix(mix);
    out.matrix(up);
  }
}
