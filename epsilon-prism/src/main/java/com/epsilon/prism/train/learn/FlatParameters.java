package com.epsilon.prism.train.learn;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import com.epsilon.prism.kernel.TrainingKernels;
import com.epsilon.prism.kernel.TrainingKernels.Element;
import java.nio.IntBuffer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** 重みと勾配の FP32 の列と、BF16 に丸めた列、行列積で使う写し。 */
final class FlatParameters {
  /**
   * 重みと、まとめた積和が読む順に並べた写し [outputs, groups·run]。写しの行と列は、{@link #TILE} の倍数へ切り上げる。
   *
   * <p>組 g の i 番目の列の値は、重みの first + 行·output + g·group + i·input 番目の要素。番号が負の所と、i が inputs 以上の所は 0。
   */
  private record Fragments(
      NDArray source,
      NDArray target,
      int outputs,
      int groups,
      int run,
      int inputs,
      int first,
      int output,
      int group,
      int input) {
    /** 写しの要素の数。 */
    private long size() {
      return (long) Math.ceilDiv(outputs, TILE) * TILE * Math.ceilDiv(groups * run, TILE) * TILE;
    }

    /** 同じ並べ方で、target に書く写し。 */
    private Fragments into(NDArray target) {
      return new Fragments(
          source, target, outputs, groups, run, inputs, first, output, group, input);
    }
  }

  /** 行列積のタイルの一辺。 */
  private static final int TILE = 16;

  final NDArray weights;
  final NDArray gradients;
  final NDArray rounded;
  private final Map<String, NDArray[]> copies = new HashMap<>();
  private final List<Fragments> tiles = new ArrayList<>();

  FlatParameters(NDManager owner, float[] initial) {
    weights = owner.create(initial);
    gradients = owner.zeros(weights.getShape());
    rounded = weights.toType(DataType.BFLOAT16, true);
  }

  private static NDArray window(NDArray column, long from, long to) {
    return column.get(new NDIndex(from + ":" + to));
  }

  /** FP32 の列を復元したときに、BF16 に丸め直す。 */
  void round() {
    try (var values = weights.toType(DataType.BFLOAT16, false)) {
      values.copyTo(rounded);
    }
  }

  /** 配置の違う行列をまとめて並べ直す。 */
  void rearrange(TrainingKernels kernels) {
    int limit = TrainingKernels.MAX_MATRICES;
    for (int from = 0; from < tiles.size(); from += limit) {
      var part = tiles.subList(from, Math.min(tiles.size(), from + limit));
      var arrays = new long[2 * part.size()];
      var dimensions = IntBuffer.allocate(8 * part.size());
      for (int i = 0; i < part.size(); i++) {
        var w = part.get(i);
        arrays[2 * i] = Addresses.device(w.source(), Element.BFLOAT16);
        arrays[2 * i + 1] = Addresses.device(w.target(), Element.BFLOAT16);
        dimensions.put(w.outputs()).put(w.groups()).put(w.run()).put(w.inputs());
        dimensions.put(w.first()).put(w.output()).put(w.group()).put(w.input());
      }
      kernels.arrange(arrays, dimensions.array());
    }
  }

  NDArray[] arrange(Parameters.Tensor tensor) {
    return arrange(tensor, 1, List.of(Math.toIntExact(tensor.shape().get(1))), 0);
  }

  /**
   * 列が組に分かれた重み [rows, groups·Σparts] の、まとめた積和が読む順に並べた写しを、元の行列と転置した行列の両方について持つようにする。
   *
   * @param parts 組の中の、別々の写しにする列の数。写しは、この順に続けて置く
   * @param lead 重みの前に置く、値が 0 の行の数
   */
  NDArray[] arrange(Parameters.Tensor tensor, int groups, List<Integer> parts, int lead) {
    var found = copies.get(tensor.name());
    if (found != null) return found;
    var source = window(rounded, tensor.start(), tensor.start() + tensor.size());
    int rows = lead + Math.toIntExact(tensor.shape().get(0));
    int columns = Math.toIntExact(tensor.shape().get(1));
    var made = new NDArray[2];
    for (int i = 0; i < made.length; i++) {
      boolean turned = i == 1;
      var pieces = new ArrayList<Fragments>();
      long size = 0;
      int first = -lead * columns;
      for (int part : parts) {
        int outputs = turned ? part : rows;
        int inputs = turned ? rows : part;
        // 組が 1 つなら、組の中の列の数をそろえる必要はない。
        int run = groups == 1 ? inputs : Math.ceilDiv(inputs, TILE / 2) * (TILE / 2);
        pieces.add(
            new Fragments(
                source,
                null,
                outputs,
                groups,
                run,
                inputs,
                first,
                turned ? 1 : columns,
                columns / groups,
                turned ? columns : 1));
        size += pieces.getLast().size();
        first += part;
      }
      made[i] = weights.getManager().zeros(new Shape(size), DataType.BFLOAT16);
      long at = 0;
      for (var piece : pieces) {
        long end = at + piece.size();
        tiles.add(piece.into(window(made[i], at, end)));
        at = end;
      }
    }
    copies.put(tensor.name(), made);
    return made;
  }
}
