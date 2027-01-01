package com.epsilon.prism.train.collect;

/** 1 本のネットワークで、観測の列から合法手ごとの価値を求める。 */
@FunctionalInterface
interface Inference {
  /**
   * 学習席（learners が真の行）には手の表現も返す。projection があれば、その射影で縮めてよい。
   * 答えは観測と同じ順で、呼び出し側の answers へ書く。
   */
  void infer(long[][] observations, boolean[] learners, Projection projection, Answers answers)
      throws Exception;
}
