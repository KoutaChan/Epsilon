package com.epsilon.prism.train.collect;

import java.util.SplittableRandom;
import java.util.stream.IntStream;

/** 手の表現の差から、最善手を選び分けるのに効く方向を求める。 */
final class ProjectionFit {
  private static final int N = Projection.INPUT;

  private ProjectionFit() {}

  /**
   * 差をこの射影 [N][RANK] に通した長さの二乗が、大きい方の固有ベクトルの張る空間での dᵀM⁻¹AM⁻¹d に比例する。
   * 射影を作るだけの差が無ければ null。
   */
  static float[][] projection(double[] m, double[] a) {
    double trace = 0;
    double loss = 0;
    for (int i = 0; i < N; i++) {
      trace += m[i * N + i];
      loss += a[i * N + i];
    }
    if (!Double.isFinite(trace) || !Double.isFinite(loss))
      throw new IllegalStateException("Nonfinite matrix traces: " + trace + ", " + loss);
    // 全候補の表現が等しいか、最善を争う手の間に表現の差が無い。
    if (trace == 0 || loss == 0) return null;
    for (int i = 0; i < N; i++) m[i * N + i] += 1e-3 * trace / N;
    double[] l = cholesky(m, N);
    // 部分空間の反復。v の行は常に直交させる。
    int rank = Projection.RANK;
    var v = new double[rank][N];
    var random = new SplittableRandom(7);
    for (var x : v) for (int i = 0; i < N; i++) x[i] = random.nextGaussian();
    for (int step = 0; step < 16; step++) {
      IntStream.range(0, v.length)
          .parallel()
          .forEach(k -> v[k] = solve(l, times(a, solve(l, v[k]))));
      // A の階数が足りないと残りが丸め誤差だけになるので、直交化は2回行う。
      for (int k = 0; k < v.length; k++)
        for (int pass = 0; pass < 2; pass++) {
          for (int q = 0; q < k; q++) {
            double dot = dot(v[k], v[q]);
            for (int i = 0; i < N; i++) v[k][i] -= dot * v[q][i];
          }
          double size = Math.sqrt(dot(v[k], v[k]));
          if (size == 0) return null;
          for (int i = 0; i < N; i++) v[k][i] /= size;
        }
    }
    // 張った空間の中での行列を l·lᵀ に分け、差の座標に lᵀ を掛ける。全体の大きさは後で決まるので、対角の平均を1にする。
    var inner = new double[rank * rank];
    double mean = 0;
    for (int k = 0; k < rank; k++) {
      double[] y = solve(l, times(a, solve(l, v[k])));
      for (int q = 0; q < rank; q++) inner[q * rank + k] = dot(v[q], y);
      mean += inner[k * rank + k] / rank;
    }
    for (int k = 0; k < rank; k++) inner[k * rank + k] += 1e-9 * mean;
    double[] half = cholesky(inner, rank);
    var map = new float[N][rank];
    for (int i = 0; i < N; i++)
      for (int k = 0; k < rank; k++) {
        double s = 0;
        for (int q = k; q < rank; q++) s += half[q * rank + k] * v[q][i];
        map[i][k] = (float) (s / Math.sqrt(mean));
      }
    return map;
  }

  private static double dot(double[] a, double[] b) {
    double s = 0;
    for (int i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  }

  private static double[] cholesky(double[] m, int n) {
    var l = new double[n * n];
    for (int i = 0; i < n; i++)
      for (int j = 0; j <= i; j++) {
        double s = m[i * n + j];
        for (int k = 0; k < j; k++) s -= l[i * n + k] * l[j * n + k];
        l[i * n + j] = i == j ? Math.sqrt(s) : s / l[j * n + j];
      }
    return l;
  }

  private static double[] solve(double[] l, double[] b) {
    var x = b.clone();
    for (int i = 0; i < N; i++) {
      for (int k = 0; k < i; k++) x[i] -= l[i * N + k] * x[k];
      x[i] /= l[i * N + i];
    }
    for (int i = N - 1; i >= 0; i--) {
      x[i] /= l[i * N + i];
      for (int k = 0; k < i; k++) x[k] -= l[i * N + k] * x[i];
    }
    return x;
  }

  private static double[] times(double[] a, double[] x) {
    var y = new double[N];
    for (int i = 0; i < N; i++) {
      double s = 0;
      for (int j = 0; j < N; j++) s += a[i * N + j] * x[j];
      y[i] = s;
    }
    return y;
  }
}
