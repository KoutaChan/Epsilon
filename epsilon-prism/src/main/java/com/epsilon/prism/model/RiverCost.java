package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.types.DataType;
import ai.djl.nn.Parameter;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputFormat;

/**
 * 捨てる牌の所の河の盤の値と、その相手の席の状態から、候補の層の残差へ足す値を作る段。重みは、どの相手でも同じ。
 *
 * <pre>
 * z += W_o·Σ_k silu(W_v·v_kτ + b_v) ⊙ (W_y·y_k + b_y)
 * </pre>
 *
 * <p>v は盤の値（{@link RiverReader}）、τ は遷移で捨てる牌で、牌が無ければ 0 を足す。積と和は FP32 で取り、1 回丸める。
 */
final class RiverCost extends Module {

  private final int width;
  private final int firstSeat;
  private final int firstTile;
  private final int others;
  private final int tiles;
  private final Parameter board;
  private final Parameter boardBias;
  private final Parameter seat;
  private final Parameter seatBias;
  private final Parameter output;

  /**
   * @param width 掛け合わせる幅
   */
  RiverCost(PrismShape shape, InputFormat format, int width) {
    this.width = width;
    firstSeat = TokenType.SEAT.first(format) + 1;
    firstTile = TokenType.TILE.first(format);
    others = firstTile - firstSeat;
    tiles = format.tiles();
    board = weight("board", width, RiverReader.CELL);
    boardBias = bias("boardBias", width);
    seat = weight("seat", width, shape.hidden());
    seatBias = bias("seatBias", width);
    output = zeros("output", shape.hidden(), width);
  }

  /**
   * 足す値を作る。
   *
   * @param cells 盤の値 [行, 相手, 牌, {@link RiverReader#CELL}]（計算の型）
   * @param states 幹の出力の局・席・牌 [行, 局・席・牌, H]（計算の型）
   * @return 足す値 [遷移, H]（計算の型）
   */
  NDArray forward(Context context, NetworkInputs inputs, NDArray cells, NDArray states) {
    NDArray rows = inputs.index().transitionRows();
    return context.scoped(
        scope -> {
          NDArray tile = inputs.discarded();
          NDArray position = rows.mul(tiles).add(tile.sub(1).maximum(0));
          NDArray boards = cells.swapAxes(1, 2).reshape(-1, (long) others * RiverReader.CELL);
          NDArray discarded = NDArrays.gatherRows(boards, position).reshape(-1, RiverReader.CELL);
          NDArray danger =
              Context.silu(scope.toFloat(scope.linear(discarded, board, boardBias)))
                  .reshape(-1, others, width);
          NDArray seats =
              scope.toFloat(
                  scope.linear(Context.span(states, firstSeat, firstTile), seat, seatBias));
          NDArray present = tile.gt(0).toType(DataType.FLOAT32, false).expandDims(1);
          NDArray sum =
              danger.mul(NDArrays.gatherRows(seats, rows)).sum(new int[] {1}).mul(present);
          return scope.linear(scope.toCompute(sum), output, null);
        },
        cells,
        states,
        rows,
        inputs.get(Tensor.TRANSITION_CATEGORY));
  }

  void write(WeightWriter out) {
    out.matrix(board);
    out.bias(boardBias);
    out.matrix(seat);
    out.bias(seatBias);
    out.matrix(output);
  }
}
