package com.epsilon.prism.model;

import ai.djl.nn.Parameter;
import com.epsilon.agent.observe.codec.Bfloat16;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.ShortBuffer;

/**
 * ネットワーク 1 本の重みを、カーネルが読む順に 1 つずつ書く。どの配列も {@link #ALIGNMENT} バイトの境界から始まる。
 *
 * <p>カーネルは行列の積を BF16 の重みで計算する。行列は BF16 で、行列の積に足すバイアスは BF16 に丸めた値を FP32 で書く。
 */
final class WeightWriter {

  private static final int ALIGNMENT = 256;

  private final ByteBuffer target;

  /**
   * @param target 書く所。先頭から書く
   */
  WeightWriter(ByteBuffer target) {
    this.target = target.duplicate().order(ByteOrder.LITTLE_ENDIAN).clear();
  }

  static float[] values(Parameter parameter) {
    return parameter.getArray().toFloatArray();
  }

  /** BF16 に丸めた値を返す。 */
  static float[] rounded(Parameter parameter) {
    float[] values = values(parameter);
    for (int i = 0; i < values.length; i++) values[i] = round(values[i]);
    return values;
  }

  static float round(float value) {
    return Bfloat16.toFloat(Bfloat16.fromFloat(value));
  }

  void matrix(Parameter weight) {
    matrix(values(weight));
  }

  /** 行列を BF16 で書く。 */
  void matrix(float[] weight) {
    ShortBuffer out = target.asShortBuffer();
    for (float value : weight) out.put(Bfloat16.fromFloat(value));
    advance(weight.length * Short.BYTES);
  }

  /** 行列の積に足すバイアスを書く。 */
  void bias(Parameter bias) {
    vector(rounded(bias));
  }

  void vector(Parameter parameter) {
    vector(values(parameter));
  }

  /** FP32 の値を、続けて 1 つの配列に書く。 */
  void vector(float[]... parts) {
    FloatBuffer out = target.asFloatBuffer();
    for (float[] part : parts) out.put(part);
    advance(out.position() * Float.BYTES);
  }

  /** 0 から 255 の整数を 1 バイトずつ書く。 */
  void codes(int[] codes) {
    int first = target.position();
    for (int i = 0; i < codes.length; i++) target.put(first + i, (byte) codes[i]);
    advance(codes.length);
  }

  private void advance(int bytes) {
    target.position(Math.ceilDiv(target.position() + bytes, ALIGNMENT) * ALIGNMENT);
  }

  /** 書いた物が、カーネルが読む大きさとちょうど同じであることを確かめる。 */
  void finish() {
    if (target.hasRemaining()) {
      throw new IllegalStateException(
          "The network wrote "
              + target.position()
              + " bytes of weights, but the kernels read "
              + target.capacity());
    }
  }
}
