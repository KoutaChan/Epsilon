package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Parameter;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.InputSchema.RelationAttribute;

/**
 * 相手ごとの河の盤を作り、牌と相手の席へ足す段。相手と牌の組ごとに、その相手が起こしたその牌のイベントの表現を足し、近傍の牌の分と合わせて読む。重みは、
 * どの相手でも同じ。
 *
 * <pre>
 * u_e  = silu(W_e·N(x_e) + b_e)
 * c_kt = [Σ_e u_e; W_t·N(y_t)]                       e は、相手 k が起こした、牌 t のイベント
 * v_kt = silu(W_n·[…; Σ_{s ∈ G_g(t)} c_ks / √|G_g(t)|; …] + b_n + W_s·N(y_k) + W_r·N(y_局))
 * y_t += W_o·[v_1t; v_2t; …]
 * y_k += W_p·Σ_t v_kt / √(牌の数)
 * </pre>
 *
 * <p>x_e はイベント、y は局・席・牌の埋め込み、N は RMSNorm、G_g(t) は牌 t の近傍の組 {@link TileNeighborhood}。1 マスの値 v_kt は、候補の層も
 * 読む（{@link RiverCost}）。和は FP32 で取り、1 回丸める。
 */
public final class RiverReader extends Module {

  /** 1 マスの値の数。 */
  public static final int CELL = 40;

  /** イベントの表現の幅。 */
  public static final int EVENT = 24;

  /** 1 マスへ入れる、牌の埋め込みの射影の幅。 */
  public static final int TILE = 14;

  private final int firstSeat;
  private final int firstTile;
  private final int firstEvent;
  private final int others;
  private final int tiles;
  private final double epsilon;
  private final Parameter eventNorm;
  private final Parameter entry;
  private final Parameter entryBias;
  private final Parameter tileNorm;
  private final Parameter shared;
  private final Parameter near;
  private final Parameter nearBias;
  private final Parameter seatNorm;
  private final Parameter seat;
  private final Parameter roundNorm;
  private final Parameter round;
  private final Parameter tileOutput;
  private final Parameter seatOutput;

  RiverReader(PrismShape shape, InputFormat format) {
    firstSeat = TokenType.SEAT.first(format) + 1;
    firstTile = TokenType.TILE.first(format);
    firstEvent = TokenType.EVENT.first(format);
    others = firstTile - firstSeat;
    tiles = firstEvent - firstTile;
    epsilon = shape.epsilon();
    int hidden = shape.hidden();
    eventNorm = gain("eventNorm", hidden);
    entry = weight("entry", EVENT, hidden);
    entryBias = bias("entryBias", EVENT);
    tileNorm = gain("tileNorm", hidden);
    shared = weight("shared", TILE, hidden);
    near = weight("near", CELL, (long) TileNeighborhood.COUNT * (EVENT + TILE));
    nearBias = bias("nearBias", CELL);
    seatNorm = gain("seatNorm", hidden);
    seat = weight("seat", CELL, hidden);
    roundNorm = gain("roundNorm", hidden);
    round = weight("round", CELL, hidden);
    tileOutput = zeros("tileOutput", hidden, (long) others * CELL);
    seatOutput = zeros("seatOutput", hidden, CELL);
  }

  /**
   * 盤の値を作る。
   *
   * @param tokens 全てのトークンの埋め込み [行, S, H]（計算の型）
   * @return 盤の値 [行, 相手, 牌, {@link #CELL}]（計算の型）
   */
  NDArray read(Context context, NetworkInputs inputs, NDArray tokens) {
    return context.scoped(
        scope -> cells(scope, inputs, tokens),
        tokens,
        inputs.get(Tensor.RELATION),
        inputs.index().neighborSums());
  }

  private NDArray cells(Context context, NetworkInputs inputs, NDArray tokens) {
    long rows = tokens.getShape().get(0);
    NDArray own = project(context, tokens, firstTile, firstEvent, tileNorm, shared);
    NDArray columns =
        rivers(context, inputs, tokens)
            .concat(own.expandDims(1).broadcast(rows, others, tiles, TILE), 3);
    NDArray sums = inputs.index().neighborSums();
    NDArray averaged =
        sums.div(sums.sum(new int[] {1}, true).maximum(1).sqrt())
            .matMul(columns)
            .reshape(rows * others * tiles, -1);
    NDArray mixed =
        context
            .toFloat(context.linear(context.toCompute(averaged), near, nearBias))
            .reshape(rows, others, tiles, CELL);
    NDArray seats = project(context, tokens, firstSeat, firstTile, seatNorm, seat);
    NDArray rounds = project(context, tokens, 0, 1, roundNorm, round);
    return context.toCompute(
        Context.silu(mixed.add(seats.expandDims(2)).add(rounds.expandDims(2))));
  }

  /** トークン [from, to) を正規化して射影した値（FP32）。 */
  private NDArray project(
      Context context, NDArray tokens, int from, int to, Parameter norm, Parameter weight) {
    NDArray normalized = context.norm(Context.span(tokens, from, to), norm, epsilon);
    return context.toFloat(context.linear(normalized, weight, null));
  }

  /** 相手と牌の組ごとの、その相手が起こしたその牌のイベントの表現の和 [行, 相手, 牌, {@link #EVENT}]（FP32）。 */
  private NDArray rivers(Context context, NetworkInputs inputs, NDArray tokens) {
    long rows = tokens.getShape().get(0);
    long end = tokens.getShape().get(1);
    if (end == firstEvent) {
      return context.working().zeros(new Shape(rows, others, tiles, EVENT), DataType.FLOAT32);
    }
    NDArray events = context.norm(Context.span(tokens, firstEvent, end), eventNorm, epsilon);
    NDArray units = Context.silu(context.toFloat(context.linear(events, entry, entryBias)));
    NDArray authors = matches(inputs, RelationAttribute.OWNER, firstSeat, firstTile);
    NDArray places = matches(inputs, RelationAttribute.TILE, firstTile, firstEvent);
    return authors
        .expandDims(3)
        .mul(places.expandDims(2))
        .reshape(rows, end - firstEvent, (long) others * tiles)
        .swapAxes(1, 2)
        .matMul(units)
        .reshape(rows, others, tiles, EVENT);
  }

  /** イベントの属性の値が、トークン [from, to) の値と同じ所で 1 [行, イベント, to − from]（FP32）。 */
  private NDArray matches(NetworkInputs inputs, RelationAttribute attribute, int from, int to) {
    NDArray values = inputs.relation(attribute, 0);
    return Context.span(values, firstEvent, inputs.index().tokens())
        .expandDims(2)
        .eq(Context.span(values, from, to).expandDims(1))
        .toType(DataType.FLOAT32, false);
  }

  /**
   * 盤の値を、牌と相手の席へ足す。
   *
   * @param tokens 全てのトークンの埋め込み [行, S, H]（計算の型）
   * @param cells 盤の値（{@link #read}）
   * @return 足した後の全てのトークン [行, S, H]（計算の型）
   */
  NDArray add(Context context, NDArray tokens, NDArray cells) {
    return context.scoped(
        scope -> {
          NDArray joined = cells.swapAxes(1, 2).reshape(-1, tiles, (long) others * CELL);
          NDArray total =
              scope.toFloat(cells).sum(new int[] {2}).mul((float) (1 / Math.sqrt(tiles)));
          NDArray seats =
              Context.span(tokens, firstSeat, firstTile)
                  .add(scope.linear(scope.toCompute(total), seatOutput, null));
          NDArray boards =
              Context.span(tokens, firstTile, firstEvent)
                  .add(scope.linear(joined, tileOutput, null));
          return Context.replace(tokens, firstSeat, firstEvent, seats.concat(boards, 1));
        },
        tokens,
        cells);
  }

  void write(WeightWriter out) {
    out.vector(eventNorm);
    out.matrix(entry);
    out.bias(entryBias);
    out.vector(tileNorm);
    out.matrix(shared);
    out.matrix(near);
    out.bias(nearBias);
    out.vector(seatNorm);
    out.matrix(seat);
    out.vector(roundNorm);
    out.matrix(round);
    out.matrix(tileOutput);
    out.matrix(seatOutput);
  }
}
