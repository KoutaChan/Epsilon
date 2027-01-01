package com.epsilon.prism.model;

import java.util.stream.IntStream;

/**
 * 埋め込みの表に折り込む、最初の Attention の射影。
 *
 * <p>最初の層が読むトークンは、埋め込みの表の行の和 x を正規化した r·diag(g)·x（r はトークンごとの倍率、g はゲイン）である。その射影 W·r·diag(g)·x は r·Mᵀ·x
 * と書けるので、表の行に前もって M = diag(g)·Wᵀ を掛けておけば、カーネルは射影の行列の積を省ける。
 *
 * @param matrix M [H, 射影の幅]
 * @param bias 射影のバイアス [射影の幅]
 */
record Fold(double[] matrix, float[] bias) {

  /** 行 [数, H] に M を掛けた行 [数, 射影の幅] を返す。 */
  float[] apply(float[] rows) {
    int width = bias.length;
    int hidden = matrix.length / width;
    var folded = new float[rows.length / hidden * width];
    IntStream.range(0, rows.length / hidden)
        .parallel()
        .forEach(
            row -> {
              var sums = new double[width];
              for (int h = 0; h < hidden; h++) {
                double value = rows[row * hidden + h];
                for (int c = 0; c < width; c++) sums[c] += value * matrix[h * width + c];
              }
              for (int c = 0; c < width; c++) folded[row * width + c] = (float) sums[c];
            });
    return folded;
  }
}
