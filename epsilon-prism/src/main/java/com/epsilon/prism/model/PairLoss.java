package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.types.DataType;

/** 測った手の対の二乗誤差。対の重みは教師と独立で、逆伝播では定数として扱う。対の重みは π⊗π と一様分布どうしの積の和。 */
public record PairLoss(ClassWeight classWeight) {
  /** 判断のクラスの重み。 */
  public enum ClassWeight {
    INVERSE_LAMBDA,
    UNIFORM
  }

  /** 判断のクラスの重みに合う対の目的関数。既定の差分整合をそのまま使うとき（温度の逆数）は null。 */
  public static PairLoss objective(ClassWeight weight) {
    return weight == ClassWeight.INVERSE_LAMBDA ? null : new PairLoss(weight);
  }

  private static final int[] ACTIONS = {1};

  /** 全ての順序対の二乗差の和は重み付き分散の二倍。手の数の二乗の配列を作らず、行内の平均を引いて求める。 */
  NDArray sum(NDArray scores, LossInputs inputs) {
    NDArray measured = inputs.measured();
    NDArray detached = scores.stopGradient();
    NDArray probability =
        PrismLoss.Softmax.of(inputs.manager(), detached.div(inputs.lambda()), measured).pi();
    NDArray mask = measured.toType(DataType.FLOAT32, false);
    NDArray uniform = mask.div(mask.sum(ACTIONS, true).maximum(1));
    NDArray error = NDArrays.where(measured, scores.sub(inputs.targets()), scores.zerosLike());
    NDArray row =
        variance(error, probability).add(variance(error, uniform).mul(PrismLoss.WEIGHT_FLOOR));
    if (classWeight == ClassWeight.INVERSE_LAMBDA) {
      row = row.div(inputs.lambda());
    }
    return row.mul(inputs.weights()).sum().mul(0.5f);
  }

  private static NDArray variance(NDArray error, NDArray weights) {
    NDArray mean = error.mul(weights).sum(ACTIONS, true);
    return error.sub(mean).square().mul(weights).sum(ACTIONS, true);
  }
}
