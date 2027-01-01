package com.epsilon.prism.train.learn;

/** 対称行列の固有ベクトル。三重対角にしてから、QL 法で解く。 */
final class SymmetricAxes {
  /** 三重対角の要素を0とみなす、大きさの比。元の値が FP32 なので、これより細かくは求めない。 */
  private static final double TOLERANCE = 1e-10;

  private final int n;

  /** 求める途中の行列。行と列を入れ替えて持ち、内側のループが隣り合う値を読むようにする。 */
  private final double[][] w;

  private final double[] d;
  private final double[] e;

  private SymmetricAxes(float[] source, int from, int n) {
    this.n = n;
    w = new double[n][n];
    d = new double[n];
    e = new double[n];
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++) {
        int at = from + i * n + j;
        if (!Float.isFinite(source[at]))
          throw new IllegalStateException("Invalid axis statistic[" + at + "] = " + source[at]);
        w[i][j] = .5 * ((double) source[at] + source[from + j * n + i]);
      }
  }

  /** source の from から始まる対称行列 [n, n] の固有ベクトルを、列に並べて target の同じ場所に書く。 */
  static void solve(float[] source, int from, int n, float[] target) {
    var solver = new SymmetricAxes(source, from, n);
    solver.reduce();
    solver.diagonalize();
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++) {
        int at = from + i * n + j;
        target[at] = (float) solver.w[j][i];
        if (!Float.isFinite(target[at]))
          throw new IllegalStateException("Invalid principal axis[" + at + "] = " + target[at]);
      }
  }

  private void reduce() {
    for (int j = 0; j < n; j++) d[j] = w[j][n - 1];
    for (int i = n - 1; i > 0; i--) {
      double scale = 0;
      double h = 0;
      for (int k = 0; k < i; k++) scale += Math.abs(d[k]);
      if (scale == 0) {
        e[i] = d[i - 1];
        for (int j = 0; j < i; j++) {
          d[j] = w[j][i - 1];
          w[j][i] = 0;
          w[i][j] = 0;
        }
      } else {
        for (int k = 0; k < i; k++) {
          d[k] /= scale;
          h += d[k] * d[k];
        }
        double f = d[i - 1];
        double g = f > 0 ? -Math.sqrt(h) : Math.sqrt(h);
        e[i] = scale * g;
        h -= f * g;
        d[i - 1] = f - g;
        for (int j = 0; j < i; j++) e[j] = 0;
        for (int j = 0; j < i; j++) {
          f = d[j];
          w[i][j] = f;
          var column = w[j];
          g = e[j] + column[j] * f + dot(column, d, j + 1, i);
          add(e, f, column, j + 1, i);
          e[j] = g;
        }
        f = 0;
        for (int j = 0; j < i; j++) {
          e[j] /= h;
          f += e[j] * d[j];
        }
        double half = f / (h + h);
        for (int j = 0; j < i; j++) e[j] -= half * d[j];
        for (int j = 0; j < i; j++) {
          f = d[j];
          g = e[j];
          var column = w[j];
          for (int k = j; k < i; k++) column[k] -= f * e[k] + g * d[k];
          d[j] = column[i - 1];
          column[i] = 0;
        }
      }
      d[i] = h;
    }
    for (int i = 0; i < n - 1; i++) {
      w[i][n - 1] = w[i][i];
      w[i][i] = 1;
      double h = d[i + 1];
      var next = w[i + 1];
      if (h != 0) {
        for (int k = 0; k <= i; k++) d[k] = next[k] / h;
        for (int j = 0; j <= i; j++) add(w[j], -dot(next, w[j], 0, i + 1), d, 0, i + 1);
      }
      for (int k = 0; k <= i; k++) next[k] = 0;
    }
    for (int j = 0; j < n; j++) {
      d[j] = w[j][n - 1];
      w[j][n - 1] = 0;
    }
    w[n - 1][n - 1] = 1;
    e[0] = 0;
  }

  private void diagonalize() {
    System.arraycopy(e, 1, e, 0, n - 1);
    e[n - 1] = 0;
    double f = 0;
    double largest = 0;
    for (int l = 0; l < n; l++) {
      largest = Math.max(largest, Math.abs(d[l]) + Math.abs(e[l]));
      int m = l;
      while (m < n - 1 && Math.abs(e[m]) > TOLERANCE * largest) m++;
      while (m > l && Math.abs(e[l]) > TOLERANCE * largest) {
        double g = d[l];
        double p = (d[l + 1] - g) / (2 * e[l]);
        double r = p < 0 ? -Math.hypot(p, 1) : Math.hypot(p, 1);
        d[l] = e[l] / (p + r);
        d[l + 1] = e[l] * (p + r);
        double after = d[l + 1];
        double h = g - d[l];
        for (int i = l + 2; i < n; i++) d[i] -= h;
        f += h;
        p = d[m];
        double c = 1;
        double c2 = 1;
        double c3 = 1;
        double second = e[l + 1];
        double s = 0;
        double s2 = 0;
        for (int i = m - 1; i >= l; i--) {
          c3 = c2;
          c2 = c;
          s2 = s;
          g = c * e[i];
          h = c * p;
          r = Math.sqrt(p * p + e[i] * e[i]);
          e[i + 1] = s * r;
          s = e[i] / r;
          c = p / r;
          p = c * d[i] - s * g;
          d[i + 1] = h + s * (c * g + s * d[i]);
          rotate(w[i], w[i + 1], c, s);
        }
        p = -s * s2 * c3 * second * e[l] / after;
        e[l] = s * p;
        d[l] = c * p;
      }
      d[l] += f;
      e[l] = 0;
    }
  }

  private static double dot(double[] x, double[] y, int from, int to) {
    double a = 0;
    double b = 0;
    double c = 0;
    double d = 0;
    int k = from;
    for (; k + 3 < to; k += 4) {
      a += x[k] * y[k];
      b += x[k + 1] * y[k + 1];
      c += x[k + 2] * y[k + 2];
      d += x[k + 3] * y[k + 3];
    }
    for (; k < to; k++) a += x[k] * y[k];
    return a + b + c + d;
  }

  private static void add(double[] target, double scale, double[] x, int from, int to) {
    for (int k = from; k < to; k++) target[k] += scale * x[k];
  }

  private static void rotate(double[] x, double[] y, double c, double s) {
    for (int k = 0; k < x.length; k++) {
      double h = y[k];
      y[k] = s * x[k] + c * h;
      x[k] = c * x[k] - s * h;
    }
  }
}
