package com.epsilon.prism.inference;

import com.epsilon.agent.runtime.DecisionDevicePipeline.Work;
import java.util.concurrent.CompletableFuture;

/** 1 つの GPU に置いたモデル。符号化を終えた要求を、共有するパイプラインのスロットで計算する。 */
interface DeviceInference extends AutoCloseable {

  /** このモデルが読む入力を書く、作業領域の置き場。 */
  EncodingPool encodings();

  /**
   * 1 つの要求の計算を作る。GPU にはまだ何も出さない。
   *
   * @param encoding 入力を書き終えた作業領域
   * @param result 答えを書き終えるか、失敗したときに完了させる結果
   */
  Work work(Encoding encoding, CompletableFuture<Void> result);

  /** モデルを解放する。計算が全て終わってから呼ぶ。 */
  @Override
  void close();
}
