package com.epsilon.prism.model;

import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.AbstractBlock;
import ai.djl.nn.Block;
import ai.djl.nn.Parameter;
import ai.djl.training.ParameterStore;
import ai.djl.util.PairList;
import java.util.SplittableRandom;

/**
 * ネットワークの部品の基底クラス。パラメーターを、形と初期値の広がりと一緒に登録する。登録の順は、重みのファイルの並びになる。
 *
 * <p>部品は型のついたメソッドで計算し、DJL の forward は使わない。
 */
public abstract class Module extends AbstractBlock {

  /** 埋め込みの表の初期値の標準偏差。 */
  private static final double TABLE = .02;

  /** 線形層の重み [出力, 入力] を登録する。初期値の標準偏差は 1/√入力の数。 */
  protected final Parameter weight(String name, long outputs, long inputs) {
    return weight(name, outputs, inputs, 1);
  }

  /**
   * 線形層の重み [出力, 入力] を登録する。
   *
   * @param scale 初期値の標準偏差の、1/√入力の数に対する倍率
   */
  protected final Parameter weight(String name, long outputs, long inputs, double scale) {
    return add(
        name,
        Parameter.Type.WEIGHT,
        new Shape(outputs, inputs),
        InitialValues.random(scale / Math.sqrt(inputs), null));
  }

  /**
   * 線形層の重み [出力, 入力] を登録する。
   *
   * @param scale 初期値の標準偏差の、1/√入力の数に対する倍率
   * @param columns 初期値に掛ける、入力ごとの倍率
   */
  protected final Parameter weight(String name, long outputs, double scale, float[] columns) {
    return add(
        name,
        Parameter.Type.WEIGHT,
        new Shape(outputs, columns.length),
        InitialValues.random(scale / Math.sqrt(columns.length), columns));
  }

  /**
   * 出力が 1 つの線形層の重み [入力] を登録する。
   *
   * @param scale 初期値の標準偏差の、1/√入力の数に対する倍率
   */
  protected final Parameter readout(String name, long inputs, double scale) {
    return add(
        name,
        Parameter.Type.WEIGHT,
        new Shape(inputs),
        InitialValues.random(scale / Math.sqrt(inputs), null));
  }

  /** 埋め込みの表 [行, 次元] を登録する。 */
  protected final Parameter table(String name, long rows, long dimension) {
    return add(
        name, Parameter.Type.WEIGHT, new Shape(rows, dimension), InitialValues.random(TABLE, null));
  }

  /** 0 で始めるバイアスを登録する。 */
  protected final Parameter bias(String name, long size) {
    return add(name, Parameter.Type.BIAS, new Shape(size), InitialValues.constant(0));
  }

  /** 1 で始める RMSNorm のゲインを登録する。 */
  protected final Parameter gain(String name, long width) {
    return add(name, Parameter.Type.GAMMA, new Shape(width), InitialValues.constant(1));
  }

  /** 0 で始めるパラメーターを登録する。 */
  protected final Parameter zeros(String name, long... shape) {
    return add(name, Parameter.Type.OTHER, new Shape(shape), InitialValues.constant(0));
  }

  /** FFN を登録する。戻す側の線形層は、残差を足す出口なので小さく始める。 */
  protected final FeedForward feedForward(
      String norm, String up, String down, int width, PrismShape shape) {
    int hidden = shape.hidden();
    return new FeedForward(
        gain(norm, hidden),
        weight(up, width, hidden),
        bias(up + "Bias", width),
        weight(down, hidden, width, shape.residualScale()),
        bias(down + "Bias", hidden),
        shape.epsilon());
  }

  private Parameter add(String name, Parameter.Type type, Shape shape, InitialValues initial) {
    return addParameter(
        Parameter.builder()
            .setName(name)
            .setType(type)
            .optShape(shape)
            .optInitializer(initial)
            .build());
  }

  /**
   * 全てのパラメーターの初期値を、FP32 で作る。乱数列は、登録の順にパラメーターごとに分ける。
   *
   * @param seed 乱数の種
   */
  public final void initialize(NDManager manager, long seed) {
    var random = new SplittableRandom(seed);
    for (Parameter parameter : getParameters().values()) {
      InitialValues initial = (InitialValues) parameter.getInitializer();
      parameter.setInitializer(initial.with(random.split()));
    }
    initialize(manager, DataType.FLOAT32);
  }

  @Override
  protected final void initializeChildBlocks(NDManager manager, DataType type, Shape... inputs) {
    for (Block child : getChildren().values()) child.initialize(manager, type, inputs);
  }

  @Override
  protected final NDList forwardInternal(
      ParameterStore store, NDList inputs, boolean training, PairList<String, Object> params) {
    throw new UnsupportedOperationException("Use the typed entry point");
  }

  @Override
  public final Shape[] getOutputShapes(Shape[] inputShapes) {
    throw new UnsupportedOperationException("Shapes follow PrismShape");
  }
}
