package com.epsilon.agent.play;

/** 半荘ごとの処理と、始めてよい半荘の数を決める。 */
public interface TableHooks {

  TableHooks PLAIN = new TableHooks() {};

  /** 最初の局を配る前に、半荘を始めるスレッドで 1 度呼ぶ。 */
  default RunHooks forGame(GameKey game) {
    return RunHooks.NONE;
  }

  /**
   * 卓を打ち切るなら true。一度 true を返したら、その後も true を返す。打ち切った後は新しい半荘を始めず、走っている半荘が全て終われば卓を
   * 終える。ドライバのスレッドで呼ぶ。
   */
  default boolean stopped() {
    return false;
  }

  /**
   * 始めてよい半荘の数（計画の並びの先頭から数える）。並びのそれより後の半荘は、数が増えるまで始めない。ドライバのスレッドで、半荘を
   * 始める前に毎回呼ぶ。数は減らさない。走っている半荘が全て終わるまでに数を増やすか打ち切らないと、卓は止まったとみなして失敗する。
   */
  default int startable() {
    return Integer.MAX_VALUE;
  }
}
