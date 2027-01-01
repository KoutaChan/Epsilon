package com.epsilon.prism.kernel;

/**
 * V4 の学習の演算。1 つのルールの演算を、GPU の 1 本のストリームに積む。
 *
 * <p>引数の配列は、native の同じ段の構造体のフィールドを、宣言の順に並べた物である。GPU のメモリは先頭の番地で渡し、使わない所は 0 にする。
 * 個数と番地の誤りは {@link IllegalArgumentException} になる。
 *
 * <p>ストリームは、呼び出すスレッドで PyTorch が使っている物でなければならない。どの演算も積むだけで、終わるのを待たない。
 */
public final class TrainingKernels {

  /** {@link #arrange} が 1 回に並べ直せる行列の数。 */
  public static final int MAX_MATRICES = 56;

  /** 配列の要素の型。並びは native の TensorElement と同じ。 */
  public enum Element {
    INT16,
    INT32,
    BFLOAT16,
    FLOAT32,
    UINT8
  }

  /**
   * 1 つの段が使う GPU のメモリ。
   *
   * @param saved 順伝播が、逆伝播のために残す値のバイト数
   * @param scratch 逆伝播の途中の値のバイト数
   */
  public record Memory(long saved, long scratch) {}

  private final int device;
  private final long stream;
  private final int seats;

  /**
   * @param device GPU の番号
   * @param stream 演算を積むストリームの番地
   * @param seats 3 か 4
   * @throws IllegalArgumentException GPU の世代に対応していないとき
   * @throws IllegalStateException ライブラリを読み込めないとき
   */
  public TrainingKernels(int device, long stream, int seats) {
    KernelLibrary.load();
    KernelLibrary.architecture(device);
    this.device = device;
    this.stream = stream;
    this.seats = seats;
  }

  /**
   * 配列のデータの先頭の番地。
   *
   * @param tensor PtNDArray の handle
   * @param element 配列の要素の型。違えば例外を投げる
   * @param gpu データが GPU にあるなら true。違えば例外を投げる
   */
  public static long address(long tensor, Element element, boolean gpu) {
    KernelLibrary.load();
    return tensorAddress(tensor, element.ordinal(), gpu);
  }

  /**
   * 重みの行列を、行列積が読む順に並べ直して写す。
   *
   * @param arrays 行列ごとに、写す元と写す先
   * @param dimensions 行列ごとに、FragmentMatrix の 8 つの大きさ
   */
  public void arrange(long[] arrays, int[] dimensions) {
    fragmentMatrices(device, stream, seats, arrays, dimensions);
  }

  /** 盤と Encoder の段が使うメモリ。shape は TrunkShape。 */
  public Memory trunkMemory(int[] shape) {
    long[] sizes = new long[2];
    trunkMemory(seats, shape, sizes);
    return new Memory(sizes[0], sizes[1]);
  }

  /**
   * 盤と Encoder の段の順伝播。
   *
   * @param shape TrunkShape
   * @param epsilon RMSNorm の分母に足す値
   * @param scale 関係の項に掛ける値
   * @param parameters TrunkParameters
   * @param inputs TrunkInputs
   * @param saved 逆伝播のために残す値
   * @param states 書き出すトークンの状態（BF16）
   */
  public void trunkForward(
      int[] shape,
      float epsilon,
      float scale,
      long[] parameters,
      long[] inputs,
      long saved,
      long states) {
    trunkForward(device, stream, seats, shape, epsilon, scale, parameters, inputs, saved, states);
  }

  /**
   * 盤と Encoder の段の逆伝播。勾配は parameters が指す所に足す。
   *
   * @param scratch 途中の値
   * @param gradStates トークンの状態の勾配（BF16）
   */
  public void trunkBackward(
      int[] shape,
      float epsilon,
      float scale,
      long[] parameters,
      long[] inputs,
      long saved,
      long scratch,
      long gradStates) {
    trunkBackward(
        device,
        stream,
        seats,
        shape,
        epsilon,
        scale,
        parameters,
        inputs,
        saved,
        scratch,
        gradStates);
  }

  /** 手の層が使うメモリ。shape は TransitionShape。 */
  public Memory transitionMemory(int[] shape) {
    long[] sizes = new long[2];
    transitionMemory(seats, shape, sizes);
    return new Memory(sizes[0], sizes[1]);
  }

  /**
   * 手の層の順伝播。
   *
   * @param shape TransitionShape
   * @param epsilon RMSNorm の分母に足す値
   * @param scale 注意の重みに掛ける値
   * @param parameters TransitionParameters
   * @param inputs TransitionInputs
   * @param saved 逆伝播のために残す値
   * @param output 書き出す遷移の表現（BF16）
   */
  public void transitionForward(
      int[] shape,
      float epsilon,
      float scale,
      long[] parameters,
      long[] inputs,
      long saved,
      long output) {
    transitionForward(
        device, stream, seats, shape, epsilon, scale, parameters, inputs, saved, output);
  }

  /**
   * 手の層の逆伝播。勾配は parameters が指す所に足す。
   *
   * @param scratch 途中の値
   * @param gradOutput 遷移の表現の勾配（BF16）
   * @param gradLeading 順位の頭が読む、行の先頭のトークンの勾配（FP32）。無ければ 0
   * @param gradStates 書き出すトークンの状態の勾配（BF16）
   */
  public void transitionBackward(
      int[] shape,
      float epsilon,
      float scale,
      long[] parameters,
      long[] inputs,
      long saved,
      long scratch,
      long gradOutput,
      long gradLeading,
      long gradStates) {
    transitionBackward(
        device,
        stream,
        seats,
        shape,
        epsilon,
        scale,
        parameters,
        inputs,
        saved,
        scratch,
        gradOutput,
        gradLeading,
        gradStates);
  }

  /** 学習の頭が使う途中の値のバイト数。shape は HeadShape。 */
  public long valueHeadsMemory(int[] shape) {
    return valueHeadsMemory(seats, shape);
  }

  /**
   * 学習の頭の、損失・損失の勾配・頭の重みの勾配。
   *
   * @param shape HeadShape
   * @param epsilon RMSNorm の分母に足す値
   * @param objective HeadObjective
   * @param parameters HeadParameters。勾配は、この配列が指す所に足す
   * @param inputs HeadInputs
   * @param scratch 途中の値
   * @param outputs HeadOutputs
   */
  public void valueHeads(
      int[] shape,
      float epsilon,
      float[] objective,
      long[] parameters,
      long[] inputs,
      long scratch,
      long[] outputs) {
    valueHeads(
        device, stream, seats, shape, epsilon, objective, parameters, inputs, scratch, outputs);
  }

  /**
   * 打つ価値の重みを、Adam で 1 歩進める。
   *
   * @param step AdamStep
   * @param rate 学習率
   * @param offset 入力の平均を引く係数
   * @param arrays ActorState
   */
  public void actorStep(float[] step, float rate, float offset, long[] arrays) {
    actorStep(device, stream, step, rate, offset, arrays);
  }

  /**
   * 残りの重みを、主軸に回した座標の Adam で 1 歩進める。
   *
   * @param counts AxisCounts
   * @param step AdamStep
   * @param keep 二乗の平均に残す割合
   * @param arrays AxisArrays
   */
  public void axisStep(int[] counts, float[] step, float keep, long[] arrays) {
    axisStep(device, stream, counts, step, keep, arrays);
  }

  private static native void fragmentMatrices(
      int device, long stream, int seats, long[] arrays, int[] dimensions);

  private static native void trunkMemory(int seats, int[] shape, long[] sizes);

  private static native void trunkForward(
      int device,
      long stream,
      int seats,
      int[] shape,
      float epsilon,
      float scale,
      long[] parameters,
      long[] inputs,
      long saved,
      long states);

  private static native void trunkBackward(
      int device,
      long stream,
      int seats,
      int[] shape,
      float epsilon,
      float scale,
      long[] parameters,
      long[] inputs,
      long saved,
      long scratch,
      long gradStates);

  private static native void transitionMemory(int seats, int[] shape, long[] sizes);

  private static native void transitionForward(
      int device,
      long stream,
      int seats,
      int[] shape,
      float epsilon,
      float scale,
      long[] parameters,
      long[] inputs,
      long saved,
      long output);

  private static native void transitionBackward(
      int device,
      long stream,
      int seats,
      int[] shape,
      float epsilon,
      float scale,
      long[] parameters,
      long[] inputs,
      long saved,
      long scratch,
      long gradOutput,
      long gradLeading,
      long gradStates);

  private static native long valueHeadsMemory(int seats, int[] shape);

  private static native void valueHeads(
      int device,
      long stream,
      int seats,
      int[] shape,
      float epsilon,
      float[] objective,
      long[] parameters,
      long[] inputs,
      long scratch,
      long[] outputs);

  private static native void actorStep(
      int device, long stream, float[] step, float rate, float offset, long[] arrays);

  private static native void axisStep(
      int device, long stream, int[] counts, float[] step, float keep, long[] arrays);

  private static native long tensorAddress(long tensor, int element, boolean gpu);
}
