package com.epsilon.reviewer.analysis;

import java.util.concurrent.CancellationException;

/** 解析の進み具合を受け取り、取り消されていれば止める。 */
@FunctionalInterface
public interface Progress {
  /**
   * 判断の評価を待つ間と、イベントを書いた後に、繰り返し呼ぶ。
   *
   * @param percent 進み具合（0〜99 %）
   * @throws CancellationException 解析が取り消された
   */
  void update(int percent);
}
