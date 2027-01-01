package com.epsilon.prism.inference;

import com.epsilon.agent.policy.BatchCompletion;
import com.epsilon.agent.runtime.DecisionInferenceIngress;

/** 判断をまとめて受け取り、モデルの価値から打つ手を選ぶ。 */
sealed interface Inference extends AutoCloseable permits CpuInference, GpuInference {

  /**
   * 1 つの要求の分の容量を、待たずに予約する。
   *
   * @throws IllegalStateException 閉じ始めているとき
   */
  DecisionInferenceIngress.Attempt tryAcquire();

  /** 上限まで集まっていない要求でも、すぐに出してほしいなら true。 */
  boolean needsWork();

  /**
   * 要求に答える。
   *
   * @param ingress {@link #tryAcquire} で取った予約。失敗したときも、ここで返す
   * @return 全ての答えを書き終えると完了する
   */
  BatchCompletion answer(Request request, DecisionInferenceIngress ingress);

  /** 受け取った要求に全て答えてから閉じる。 */
  @Override
  void close();
}
