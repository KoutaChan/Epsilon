package com.epsilon.prism.kernel;

import java.nio.ByteBuffer;

/**
 * モデル 1 つの推論を、GPU の 1 本のストリームで進める計画。モデルが持つ全てのネットワークの重みと、1 回の計算に使うメモリを GPU に持つ。
 *
 * <p>同時に 2 本のスレッドから使わない。ストリームは呼び出し側の物で、計画を閉じるまで閉じない。
 */
public final class InferencePlan implements AutoCloseable {

  /** 手の表現の幅。 */
  public static final int HIDDEN = 256;

  /** 射影で縮めた、手の表現の幅。 */
  public static final int PROJECTED = 16;

  /** native の計画の番地。閉じたら 0。 */
  private long plan;

  /**
   * 計画を作る。
   *
   * @param device GPU の番号
   * @param stream 計算を積むストリームの番地
   * @param declaration モデルの形と、1 回に計算する個数の上限
   * @throws IllegalArgumentException 宣言の形か、GPU の世代に対応していないとき
   * @throws IllegalStateException ライブラリを読み込めないとき、または GPU のメモリが足りないとき
   */
  public InferencePlan(int device, long stream, int[] declaration) {
    KernelLibrary.load();
    KernelLibrary.architecture(device);
    plan = open(device, stream, declaration);
  }

  /** ネットワーク 1 本の重みのバイト列の大きさ。 */
  public long weightBytes() {
    return weightBytes(plan());
  }

  /**
   * ネットワーク 1 本の重みを替える。GPU に写し終えてから返る。
   *
   * @param network ネットワークの番号
   * @param weights 重みのバイト列（direct）
   */
  public void publish(int network, ByteBuffer weights) {
    publish(plan(), network, weights);
  }

  /**
   * 続きの番号のネットワークの計算を、ストリームに積む。計算が終わるまで、入力と出力のバッファを書き換えない。
   *
   * @param firstNetwork 最初のネットワークの番号
   * @param networks ネットワークの数
   * @param input 入力（direct）。先頭から読む
   * @param counts 行・イベント・遷移・手の数、入力のバイト数、領域ごとの始まり（バイト）
   * @param output 答えを書く所（direct、FP32）。ネットワークごとに、手ごとの価値の後に、先頭から learnerActions 個の手の表現が続く
   * @param learnerActions 表現も書く手の数。行の途中では切らない
   * @param projection 表現を縮める行列 [{@link #HIDDEN}, {@link #PROJECTED}]。null なら縮めない
   * @throws IllegalArgumentException 個数が計画の上限を超えるとき、または入力の並びが違うとき
   */
  public void submit(
      int firstNetwork,
      int networks,
      ByteBuffer input,
      int[] counts,
      ByteBuffer output,
      int learnerActions,
      float[] projection) {
    submit(plan(), firstNetwork, networks, input, counts, output, learnerActions, projection);
  }

  /** ストリームに積んだ計算が終わるのを待って、計画を解放する。 */
  @Override
  public void close() {
    if (plan == 0) return;
    long closed = plan;
    plan = 0;
    close(closed);
  }

  private long plan() {
    if (plan == 0) throw new IllegalStateException("The inference plan is closed");
    return plan;
  }

  private static native long open(int device, long stream, int[] declaration);

  private static native long weightBytes(long plan);

  private static native void publish(long plan, int network, ByteBuffer weights);

  private static native void submit(
      long plan,
      int firstNetwork,
      int networks,
      ByteBuffer input,
      int[] counts,
      ByteBuffer output,
      int learnerActions,
      float[] projection);

  private static native void close(long plan);
}
