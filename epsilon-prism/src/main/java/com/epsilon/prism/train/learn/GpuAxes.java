package com.epsilon.prism.train.learn;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import com.epsilon.prism.kernel.TrainingKernels;
import com.epsilon.prism.kernel.TrainingKernels.Element;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** 主軸の座標での 1 歩を、GPU で全ての行列をまとめて進める。重みを丸めた値の列も書き直す。 */
final class GpuAxes implements GradientAxes.Kernel {
  /** 1 つのウェーブが受け持つ、積の行と列の数。axis_step.cu と同じ値。 */
  private static final int ROWS = 32;

  private static final int COLUMNS = 64;

  private final TrainingKernels kernels;
  private final FlatParameters parameters;
  private final GradientAxes.State state;

  /** 受け持つ範囲の表ごとの行の数と、主軸の座標で進める重みの数と、全ての重みの数。並びは native の AxisCounts と同じ。 */
  private final int[] counts;

  /** 行列の表と、受け持つ範囲の表。flips は転置した行列の範囲。列の並びは native の AxisBlock・AxisTile と同じ。 */
  private final NDArray blocks;

  private final NDArray tiles;
  private final NDArray flips;
  private final NDArray squares;

  /** 途中の値の置き場。 */
  private final NDArray work;

  private final NDArray turned;
  private final NDArray shifts;

  GpuAxes(
      NDManager owner,
      TrainingKernels kernels,
      FlatParameters parameters,
      GradientAxes.State state) {
    this.kernels = kernels;
    this.parameters = parameters;
    this.state = state;
    long total = parameters.weights.size();
    List<int[]> tiles = new ArrayList<>();
    List<int[]> flips = new ArrayList<>();
    List<int[]> squares = new ArrayList<>();
    for (int k = 0; k < state.blocks().size(); k++) {
      var b = state.blocks().get(k);
      cover(tiles, k, b.rows(), b.columns());
      cover(flips, k, b.columns(), b.rows());
      half(squares, k, b.rows(), 0);
      half(squares, k, b.columns(), 1);
    }
    counts =
        new int[] {
          tiles.size(), flips.size(), squares.size(), state.turned(), Math.toIntExact(total)
        };
    blocks = table(owner, state.blocks().stream().map(AxisLayout.Block::values).toList());
    this.tiles = table(owner, tiles);
    this.flips = table(owner, flips);
    this.squares = table(owner, squares);
    var spare = new Shape(state.turned() + AxisLayout.SPARE);
    work = owner.zeros(spare);
    turned = owner.zeros(spare);
    shifts = owner.zeros(new Shape(total));
  }

  /** 行列を、ウェーブ 1 つずつの範囲に分ける。 */
  private static void cover(List<int[]> tiles, int block, int rows, int columns) {
    for (int row = 0; row < rows; row += ROWS)
      for (int column = 0; column < columns; column += COLUMNS)
        tiles.add(new int[] {block, row, column, 0});
  }

  /** 対称な二乗平均の、対角とその下の側だけを、ウェーブ 1 つずつの範囲に分ける。side は、出力の側（0）と入力の側（1）。 */
  private static void half(List<int[]> tiles, int block, int size, int side) {
    for (int row = 0; row < size; row += ROWS)
      for (int column = 0; column < Math.min(size, row + ROWS); column += COLUMNS)
        tiles.add(new int[] {block, row, column, side});
  }

  private static NDArray table(NDManager owner, List<int[]> rows) {
    return owner.create(
        rows.stream().flatMapToInt(Arrays::stream).toArray(),
        new Shape(rows.size(), rows.get(0).length));
  }

  @Override
  public void step(AdamStep adam, float keep) {
    kernels.axisStep(
        counts,
        adam.values(),
        keep,
        new long[] {
          Addresses.device(blocks, Element.INT32),
          Addresses.device(tiles, Element.INT32),
          Addresses.device(flips, Element.INT32),
          Addresses.device(squares, Element.INT32),
          Addresses.device(parameters.gradients, Element.FLOAT32),
          Addresses.device(parameters.weights, Element.FLOAT32),
          Addresses.device(parameters.rounded, Element.BFLOAT16),
          Addresses.device(state.means(), Element.FLOAT32),
          Addresses.device(state.scales(), Element.FLOAT32),
          Addresses.device(state.bases(), Element.FLOAT32),
          Addresses.device(state.squares(), Element.FLOAT32),
          Addresses.device(state.first(), Element.FLOAT32),
          Addresses.device(state.second(), Element.FLOAT32),
          Addresses.device(state.rates(), Element.FLOAT32),
          Addresses.device(work, Element.FLOAT32),
          Addresses.device(turned, Element.FLOAT32),
          Addresses.device(shifts, Element.FLOAT32),
          Addresses.device(state.order(), Element.INT32)
        });
  }
}
