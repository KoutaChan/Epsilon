package com.epsilon.prism.train.learn;

import ai.djl.ndarray.NDArray;

/** {@link GradientAxes.Kernel} の式のとおりに、素の Java で 1 歩進める。 */
class PlainAxes implements GradientAxes.Kernel {
  /** 進める列を渡されて、1 歩の計算を作る。 */
  interface Rule {
    PlainAxes on(NDArray weights, NDArray gradients, GradientAxes.State state);
  }

  private final NDArray weights;
  private final NDArray gradients;
  private final GradientAxes.State state;
  private final int[] order;
  private final float[] scales;
  final float[] rates;

  /** 進めている間のモーメント。 */
  float[] first;

  float[] second;

  /** 最後の歩。並びはモーメントと同じ。 */
  float[] moves;

  PlainAxes(NDArray weights, NDArray gradients, GradientAxes.State state) {
    this.weights = weights;
    this.gradients = gradients;
    this.state = state;
    order = state.order().toIntArray();
    rates = state.rates().toFloatArray();
    scales = state.scales().toFloatArray();
  }

  /** モーメントを進めて、歩を返す。at はモーメントの列の中の場所。 */
  float move(AdamStep s, int at, float total) {
    float gradient = total * s.inverseRows();
    first[at] = s.beta1() * first[at] + s.firstWeight() * gradient;
    second[at] = s.beta2() * second[at] + s.secondWeight() * gradient * gradient;
    double size = Math.sqrt(second[at] * s.secondScale()) + s.epsilon();
    return (float) (first[at] * s.firstScale() / size * (rates[at] * s.scale()));
  }

  @Override
  public void step(AdamStep adam, float keep) {
    float[] w = weights.toFloatArray();
    float[] g = gradients.toFloatArray();
    float[] bases = state.bases().toFloatArray();
    float[] squares = state.squares().toFloatArray();
    float[] means = state.means().toFloatArray();
    first = state.first().toFloatArray();
    second = state.second().toFloatArray();
    moves = new float[w.length];
    var shifts = new double[w.length];
    for (var b : state.blocks()) {
      int m = b.rows();
      int n = b.columns();
      var x = new double[m * n];
      for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
          double line = b.offset() < 0 ? 0 : g[b.offset() + i] * (double) means[b.center() + j];
          x[i * n + j] = (g[b.weight() + i * b.stride() + j] - line) * scales[b.scale() + j];
        }
      if (keep >= 0) {
        var t = transposed(x, m, n);
        blend(squares, b.left(), product(x, t, m, n, m), keep);
        blend(squares, b.right(), product(t, x, n, m, n), keep);
      }
      double[] left = part(bases, b.left(), m);
      double[] right = part(bases, b.right(), n);
      var turned = product(product(transposed(left, m, m), x, m, m, n), right, m, n, n);
      for (int i = 0; i < turned.length; i++) {
        int at = b.moment() + i;
        turned[i] = moves[at] = move(adam, at, (float) turned[i]);
      }
      var back = product(product(left, turned, m, m, n), transposed(right, n, n), m, n, n);
      for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
          double value = back[i * n + j] * scales[b.scale() + j];
          w[b.weight() + i * b.stride() + j] += (float) value;
          if (b.offset() >= 0) shifts[b.offset() + i] += value * means[b.center() + j];
        }
    }
    for (int i = state.turned(); i < order.length; i++) {
      moves[i] = move(adam, i, g[order[i]]);
      w[order[i]] += (float) (moves[i] - shifts[order[i]]);
    }
    write(w, weights);
    write(squares, state.squares());
    write(first, state.first());
    write(second, state.second());
    gradients.muli(0);
  }

  /** 列の at から始まる、一辺 side の行列。 */
  private static double[] part(float[] column, int at, int side) {
    var part = new double[side * side];
    for (int i = 0; i < part.length; i++) part[i] = column[at + i];
    return part;
  }

  private static void blend(float[] column, int at, double[] square, float keep) {
    for (int i = 0; i < square.length; i++)
      column[at + i] = (float) (keep * (double) column[at + i] + (1 - keep) * square[i]);
  }

  private static double[] transposed(double[] x, int rows, int columns) {
    var t = new double[x.length];
    for (int i = 0; i < rows; i++)
      for (int j = 0; j < columns; j++) t[j * rows + i] = x[i * columns + j];
    return t;
  }

  private static double[] product(double[] a, double[] b, int rows, int depth, int columns) {
    var c = new double[rows * columns];
    for (int i = 0; i < rows; i++)
      for (int k = 0; k < depth; k++) {
        double scale = a[i * depth + k];
        for (int j = 0; j < columns; j++) c[i * columns + j] += scale * b[k * columns + j];
      }
    return c;
  }

  private static void write(float[] values, NDArray target) {
    try (var source = target.getManager().create(values)) {
      source.copyTo(target);
    }
  }
}
