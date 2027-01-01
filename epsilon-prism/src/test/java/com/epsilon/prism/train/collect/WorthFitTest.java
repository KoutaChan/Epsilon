package com.epsilon.prism.train.collect;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertNull;
import static org.testng.Assert.expectThrows;

import java.util.SplittableRandom;
import org.testng.annotations.Test;

/** 値打ちの見積もりを、式で求められる場合と突き合わせる。 */
public class WorthFitTest {
  private static final int N = Projection.INPUT;

  /** 射影を作るだけの差が無い時は見積もりを待ち、非有限の係数は受け取らない。 */
  @Test
  public void aProjectionRequiresIndependentFiniteDifferences() {
    double[] information = new double[N * N];
    double[] loss = new double[N * N];
    assertNull(ProjectionFit.projection(information, loss));
    information[0] = 1;
    assertNull(ProjectionFit.projection(information, loss));
    loss[0] = 1;
    assertNull(ProjectionFit.projection(information, loss));
    var map = new float[N][Projection.RANK];
    map[N - 1][Projection.RANK - 1] = Float.NaN;
    expectThrows(IllegalArgumentException.class, () -> new Projection(map));
  }

  /** 射影した差の長さの二乗が、dᵀM⁻¹AM⁻¹d に比例する。 */
  @Test
  public void projectionLengthsFollowTheLossInTheMeasuredSpace() {
    var random = new SplittableRandom(12);
    double[] information = new double[N * N];
    double[] loss = new double[N * N];
    for (int k = 0; k < 609; k++) {
      var x = new double[N];
      for (int i = 0; i < N; i++) x[i] = random.nextGaussian() * (i % 7 + 1);
      double[] sum = k < 600 ? information : loss;
      for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) sum[i * N + j] += x[i] * x[j];
    }
    double[] exact = information.clone();
    double trace = 0;
    for (int i = 0; i < N; i++) trace += information[i * N + i];
    for (int i = 0; i < N; i++) exact[i * N + i] += 1e-3 * trace / N;
    float[][] map = ProjectionFit.projection(information, loss);
    double low = Double.POSITIVE_INFINITY;
    double high = 0;
    for (int k = 0; k < 20; k++) {
      var d = random.doubles(N, -1, 1).toArray();
      double[] y = solve(exact, d);
      double found = 0;
      for (int c = 0; c < Projection.RANK; c++) {
        double s = 0;
        for (int i = 0; i < N; i++) s += map[i][c] * d[i];
        found += s * s;
      }
      double ratio = found / dot(y, times(loss, y));
      low = Math.min(low, ratio);
      high = Math.max(high, ratio);
    }
    assertEquals(high / low, 1, 1e-3);
  }

  /** a·y = b を共役勾配法で解く。 */
  private static double[] solve(double[] a, double[] b) {
    var y = new double[N];
    double[] r = b.clone();
    double[] p = b.clone();
    double size = dot(r, r);
    for (int step = 0; step < 2000 && size > 1e-22; step++) {
      double[] q = times(a, p);
      double s = size / dot(p, q);
      for (int i = 0; i < N; i++) {
        y[i] += s * p[i];
        r[i] -= s * q[i];
      }
      double next = dot(r, r);
      for (int i = 0; i < N; i++) p[i] = r[i] + next / size * p[i];
      size = next;
    }
    return y;
  }

  private static double dot(double[] a, double[] b) {
    double s = 0;
    for (int i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  }

  private static double[] times(double[] a, double[] x) {
    var y = new double[N];
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) y[i] += a[i * N + j] * x[j];
    return y;
  }

  @Test
  public void twoMovesCompeteInProportionToTheNormalDensityOfTheirGap() {
    for (double gap : new double[] {0, .5, 1, 2, 3}) {
      assertEquals(WorthFit.contest(new double[] {0, gap})[1][0], Math.exp(-gap * gap / 2), 1e-6);
      var weights = WorthFit.contest(new double[] {0, gap, 9});
      assertEquals(weights[1][0], Math.exp(-gap * gap / 2), 1e-6);
      assertEquals(weights[2][0] + weights[2][1], 0, 1e-6);
    }
  }
}
