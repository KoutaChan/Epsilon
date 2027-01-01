package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Activation;
import ai.djl.nn.Parameter;
import ai.djl.nn.core.Linear;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.Set;
import java.util.function.Function;

/**
 * 1 回の順伝播の文脈。途中の配列を付けるマネージャーと、計算の型を持ち、どこで丸めるかを 1 か所にまとめる。
 *
 * <p>演算の結果は最初の引数の配列のマネージャーに付く。そのため、パラメーターから作った配列は作業用のマネージャーに付け直す。付け直さないと、
 * モデルのマネージャーに残り続ける。
 *
 * @param working 途中の配列を付けるマネージャー
 * @param compute 残差と線形層の出力の型。BF16 か FP32
 * @param differentiable 型を変える前の値まで自動微分で勾配を流すか
 */
public record Context(NDManager working, DataType compute, boolean differentiable) {

  /** 推論で使う文脈を作る。 */
  public Context(NDManager working, DataType compute) {
    this(working, compute, false);
  }

  /**
   * 区切りの中で計算し、出力のほかの途中の配列を、区切りを出るときに閉じる。閉じないと、全ての層の途中の配列が順伝播の終わりまで残る。
   *
   * @param block 区切りの計算。新しく作った配列を返す
   * @param carried 計算が読む、区切りの外の配列。null は飛ばす。区切りの間だけ区切りのマネージャーに付け、出るときに戻す
   */
  NDArray scoped(Function<Context, NDArray> block, NDArray... carried) {
    return scoped(
        working, scope -> block.apply(new Context(scope, compute, differentiable)), carried);
  }

  /** 出力を owner に付け、計算を区切りのマネージャーの中で行う。 */
  static NDArray scoped(NDManager owner, Function<NDManager, NDArray> block, NDArray... carried) {
    try (NDManager scope = owner.newSubManager()) {
      Set<NDArray> attached = Collections.newSetFromMap(new IdentityHashMap<>());
      for (NDArray array : carried) {
        // 同じ配列を 2 回付けると、区切りを元のマネージャーとして覚え、区切りと一緒に閉じてしまう。
        if (array != null && attached.add(array)) array.tempAttach(scope);
      }
      NDArray output = block.apply(scope);
      output.attach(owner);
      return output;
    }
  }

  /** 作業用のマネージャーに付け直す。 */
  NDArray own(NDArray array) {
    array.attach(working);
    return array;
  }

  /** パラメーターの FP32 の値。写しは作らない。 */
  NDArray fp32(Parameter parameter) {
    return parameter.getArray();
  }

  /** パラメーターの値を計算の型にする。 */
  NDArray value(Parameter parameter) {
    return cast(fp32(parameter), compute);
  }

  /** 計算の型に丸める。 */
  NDArray toCompute(NDArray array) {
    return cast(array, compute);
  }

  NDArray toFloat(NDArray array) {
    return cast(array, DataType.FLOAT32);
  }

  private NDArray cast(NDArray array, DataType type) {
    if (array.getDataType() == type) return array;
    return own(
        differentiable && array.getDataType().isFloating()
            ? array.getNDArrayInternal().differentiableCast(type)
            : array.toType(type, false));
  }

  /**
   * 線形層を計算する。積は計算の型の値から FP32 で足し、バイアスを足してから 1 回だけ丸める。
   *
   * @param input 入力 [..., 入力の幅]（計算の型）
   * @param weight 重み [出力の幅, 入力の幅]
   * @param bias バイアス。無ければ null
   */
  NDArray linear(NDArray input, Parameter weight, Parameter bias) {
    return linear(input, value(weight), bias == null ? null : value(bias));
  }

  /** 重みとバイアスの行 [from, to) だけを使って、線形層を計算する。 */
  NDArray linear(NDArray input, Parameter weight, Parameter bias, long from, long to) {
    return linear(input, rows(value(weight), from, to), rows(value(bias), from, to));
  }

  private static NDArray linear(NDArray input, NDArray weight, NDArray bias) {
    Shape shape = input.getShape();
    int last = shape.dimension() - 1;
    if (last == 1) return Linear.linear(input, weight, bias).singletonOrThrow();
    // 3 階以上の入力では、積とバイアスの和が別々に丸まる。先頭の軸をまとめた行列にして、1 回で丸める。
    long[] dimensions = shape.getShape().clone();
    NDArray flat = input.reshape(shape.size() / dimensions[last], dimensions[last]);
    dimensions[last] = weight.getShape().get(0);
    return Linear.linear(flat, weight, bias).singletonOrThrow().reshape(new Shape(dimensions));
  }

  /** RMSNorm を計算する。入力・統計・ゲインは FP32 で、出力を計算の型に丸める。 */
  NDArray norm(NDArray input, Parameter gain, double epsilon) {
    return scoped(
        scope -> {
          NDArray values = scope.toFloat(input);
          long[] width = {values.getShape().getLastDimension()};
          return scope.toCompute(
              values.getNDArrayInternal().rmsNorm(width, scope.fp32(gain), epsilon));
        },
        input);
  }

  /** SiLU を FP32 で計算し、入力の型に丸める。 */
  static NDArray silu(NDArray input) {
    return Activation.swish(input, 1f);
  }

  /** パラメーターの行を、番号の順に FP32 で集める。 */
  NDArray gather(Parameter parameter, NDArray rows) {
    return own(NDArrays.gatherRows(fp32(parameter), rows));
  }

  private NDArray rows(NDArray array, long from, long to) {
    return own(array.get(new NDIndex("{}:{}", from, to)));
  }

  /** 第 2 軸の [from, to) を取り出す。全体なら同じ配列を返す。 */
  static NDArray span(NDArray array, long from, long to) {
    return from == 0 && to == array.getShape().get(1)
        ? array
        : array.get(new NDIndex(":, {}:{}", from, to));
  }

  /** 第 2 軸の [from, to) を値に差し替えた配列を返す。 */
  static NDArray replace(NDArray array, long from, long to, NDArray values) {
    long end = array.getShape().get(1);
    NDList parts = new NDList();
    if (from > 0) parts.add(span(array, 0, from));
    parts.add(values);
    if (to < end) parts.add(span(array, to, end));
    return parts.size() == 1 ? values : NDArrays.concat(parts, 1);
  }
}
