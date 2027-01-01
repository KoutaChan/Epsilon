package com.epsilon.prism.train.learn;

import ai.djl.ndarray.types.Shape;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 同じ形の行列をまとめ、モーメントと主軸の列での位置を決める。
 *
 * @param groups 同じ形の行列の組
 * @param turned 主軸の座標で進める重みの総数
 * @param order モーメントの列から、重みと勾配の列を引く添字
 * @param rates モーメントの順の学習率
 * @param scales 行列の列ごとの倍率。倍率の無い行列は先頭の 1 の列を読む
 * @param inputs 入力の平均を測る列の総数
 * @param side 主軸の列の長さ
 */
record AxisLayout(
    List<List<Block>> groups,
    int turned,
    int[] order,
    float[] rates,
    float[] scales,
    int inputs,
    int side) {
  private static final int SIDE = 256;
  private static final int LEAST = 40;

  /** 1 歩の計算が、行列の行や列が半端な時に、列の後ろの余りとして読む要素の数の上限。 */
  static final int SPARE = 64 * SIDE;

  /**
   * 全テンソルをつないだ列の中の行列。
   *
   * @param offset 行ごとの偏りの項の始まり。偏りの項が無ければ -1
   * @param scales 列ごとの倍率。重みを、この倍率を掛ける前の値の座標で進める。倍率が無ければ null
   */
  record Slot(String name, int at, int rows, int columns, int offset, float[] scales) {
    /** 行を q・k・v の 3 つに分け、別の行列として扱うか。 */
    private boolean triple() {
      return name.endsWith(".qkv");
    }

    /** 主軸の座標で進めるか。短い辺の行列は、元の座標で進める。 */
    boolean turns() {
      return AxisLayout.turns(rows, columns);
    }

    /** 別々に平均を取る入力の数。k と v は同じ入力を読み、q は更新するトークンだけを読む。 */
    int inputs() {
      return triple() ? 2 : 1;
    }
  }

  /**
   * 主軸の座標で進める、一辺が {@value #SIDE} 以下の行列と、それが使う列の中での始まり。並びは native の AxisBlock と同じ。
   *
   * @param weight 重み。全テンソルをつないだ列の中の始まり
   * @param stride 重みの行の間の要素の数
   * @param moment モーメントと学習率 [rows, columns]
   * @param left 出力の側の主軸と二乗平均 [rows, rows]
   * @param right 入力の側の主軸と二乗平均 [columns, columns]
   * @param offset 行ごとの偏りの項。全テンソルをつないだ列の中の始まりで、無ければ -1
   * @param center 列ごとの入力の平均。偏りの項が無ければ -1
   * @param scale 列ごとの倍率
   */
  record Block(
      int weight,
      int stride,
      int rows,
      int columns,
      int moment,
      int left,
      int right,
      int offset,
      int center,
      int scale) {
    private Block placed(int moment, int left, int right) {
      return new Block(weight, stride, rows, columns, moment, left, right, offset, center, scale);
    }

    int[] values() {
      return new int[] {weight, stride, rows, columns, moment, left, right, offset, center, scale};
    }
  }

  static AxisLayout of(List<Slot> slots, float[] rates) {
    Map<Shape, List<Block>> shapes = new LinkedHashMap<>();
    // 倍率を持たない行列は、先頭に並べた 1 を使う。
    var scales = new float[SIDE];
    Arrays.fill(scales, 1);
    int inputs = 0;
    for (var s : slots) {
      if (!s.turns()) continue;
      int down = s.triple() ? 3 : parts(s.rows);
      int across = parts(s.columns);
      int m = s.rows / down;
      int n = s.columns / across;
      int scale = 0;
      if (s.scales != null) {
        scale = scales.length;
        scales = Arrays.copyOf(scales, scale + s.columns);
        System.arraycopy(s.scales, 0, scales, scale, s.columns);
      }
      boolean centers = s.offset >= 0;
      var list = shapes.computeIfAbsent(new Shape(m, n), k -> new ArrayList<>());
      for (int i = 0; i < down; i++)
        for (int j = 0; j < across; j++)
          list.add(
              new Block(
                  s.at + i * m * s.columns + j * n,
                  s.columns,
                  m,
                  n,
                  0,
                  0,
                  0,
                  centers ? s.offset + i * m : -1,
                  centers ? inputs + (s.triple() && i > 0 ? s.columns : 0) + j * n : -1,
                  s.scales == null ? 0 : scale + j * n));
      if (centers) inputs += s.inputs() * s.columns;
    }
    int total = rates.length;
    int at = 0;
    int side = 0;
    var order = new int[total];
    var used = new boolean[total];
    for (var list : shapes.values()) {
      int m = list.get(0).rows;
      int n = list.get(0).columns;
      int across = side + list.size() * m * m;
      for (int k = 0; k < list.size(); k++) {
        var b = list.get(k).placed(at, side + k * m * m, across + k * n * n);
        list.set(k, b);
        for (int i = 0; i < m; i++)
          for (int j = 0; j < n; j++) {
            int source = b.weight + i * b.stride + j;
            if (rates[source] != rates[b.weight]) {
              throw new IllegalArgumentException("Mixed learning rates at index " + source);
            }
            used[source] = true;
            order[at++] = source;
          }
      }
      side = across + list.size() * n * n;
    }
    int turned = at;
    for (int i = 0; i < total; i++) if (!used[i]) order[at++] = i;
    var sorted = new float[total];
    for (int i = 0; i < total; i++) sorted[i] = rates[order[i]];

    return new AxisLayout(
        List.copyOf(shapes.values()), turned, order, sorted, scales, inputs, side);
  }

  List<Block> blocks() {
    return groups.stream().flatMap(List::stream).toList();
  }

  /** 主軸の座標で進める形の行列か。 */
  static boolean turns(int rows, int columns) {
    return Math.min(rows, columns) >= LEAST;
  }

  /** 長さを、{@value #SIDE} 以下の同じ長さに分ける数。 */
  private static int parts(int length) {
    int count = Math.ceilDiv(length, SIDE);
    while (length % count != 0) count++;
    return count;
  }

  /** 回す前の座標を表す単位行列を、主軸の列の並びに置く。 */
  float[] identity() {
    var values = new float[side + SPARE];
    for (var b : blocks()) {
      for (int i = 0; i < b.rows; i++) values[b.left + i * b.rows + i] = 1;
      for (int i = 0; i < b.columns; i++) values[b.right + i * b.columns + i] = 1;
    }
    return values;
  }
}
