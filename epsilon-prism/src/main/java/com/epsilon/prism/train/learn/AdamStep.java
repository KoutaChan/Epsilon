package com.epsilon.prism.train.learn;

/**
 * Adam の 1 歩の係数。並びは native の AdamStep と同じ。
 *
 * @param inverseRows 勾配の合計を、比較 1 件あたりの平均にする倍率
 * @param firstWeight 1 次のモーメントに足す勾配の重み
 * @param secondWeight 2 次のモーメントに足す、勾配の 2 乗の重み
 * @param firstScale 1 次のモーメントの、始めを 0 にした偏りを除く倍率
 * @param secondScale 2 次のモーメントの、始めを 0 にした偏りを除く倍率
 * @param scale 学習率に掛ける倍率
 */
record AdamStep(
    float inverseRows,
    float beta1,
    float firstWeight,
    float beta2,
    float secondWeight,
    float firstScale,
    float secondScale,
    float epsilon,
    float scale) {
  /**
   * @param rows 勾配を足した比較の数
   * @param time 1 から数えた更新の回数
   */
  static AdamStep of(UpdateSettings.Adam adam, int rows, long time, double scale) {
    return new AdamStep(
        1f / rows,
        (float) adam.beta1(),
        (float) (adam.beta1() == .9 ? .1 : 1 - adam.beta1()),
        (float) adam.beta2(),
        (float) (adam.beta2() == .999 ? .001 : 1 - adam.beta2()),
        (float) (1 / (1 - Math.pow(adam.beta1(), time))),
        (float) (1 / (1 - Math.pow(adam.beta2(), time))),
        (float) adam.epsilon(),
        (float) scale);
  }

  float[] values() {
    return new float[] {
      inverseRows, beta1, firstWeight, beta2, secondWeight, firstScale, secondScale, epsilon, scale
    };
  }
}
