package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.training.initializer.Initializer;
import java.util.SplittableRandom;

/**
 * パラメーターの初期値。平均 0 の一様分布か、定数。乱数はホストで作るので、同じ乱数列からはどのデバイスでも同じ値になる。
 *
 * @param deviation 一様分布の標準偏差。0 なら定数にする
 * @param constant 定数
 * @param columns 一様分布の値に掛ける、最後の軸の列ごとの倍率。null なら掛けない
 * @param random 乱数列
 */
record InitialValues(double deviation, float constant, float[] columns, SplittableRandom random)
    implements Initializer {

  static InitialValues random(double deviation, float[] columns) {
    return new InitialValues(deviation, 0, columns, new SplittableRandom(0));
  }

  static InitialValues constant(float value) {
    return new InitialValues(0, value, null, new SplittableRandom(0));
  }

  /** 乱数列だけを替える。 */
  InitialValues with(SplittableRandom random) {
    return new InitialValues(deviation, constant, columns, random);
  }

  @Override
  public NDArray initialize(NDManager manager, Shape shape, DataType type) {
    if (deviation == 0) return manager.full(shape, constant, type);
    float[] values = new float[Math.toIntExact(shape.size())];
    double bound = Math.sqrt(3) * deviation;
    for (int i = 0; i < values.length; i++) {
      values[i] = (float) random.nextDouble(-bound, bound);
      if (columns != null) values[i] *= columns[i % columns.length];
    }
    return manager.create(values, shape).toType(type, false);
  }
}
