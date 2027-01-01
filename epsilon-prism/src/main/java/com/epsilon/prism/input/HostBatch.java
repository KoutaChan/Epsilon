package com.epsilon.prism.input;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * ホストに置いた 1 バッチの入力。1 つのバッファに、{@link InputBlob.Tensor} の順に領域を並べる（リトルエンディアン）。領域の位置は {@link
 * BatchPlan} が決める。
 *
 * <p>計画を確定した後は、何本かのスレッドが、同じバッチの別の行を同時に書いてよい。
 */
public final class HostBatch {

  private final ByteBuffer blob;
  private final BatchPlan plan;

  /**
   * @param blob 入力を書くバッファ。{@link BatchPlan#maxBytes} バイト以上。このバッチが持ち、バイト順をリトルエンディアンにする
   * @throws IllegalArgumentException バッファが足りないとき
   */
  public HostBatch(InputFormat format, BatchPlan.Capacity capacity, ByteBuffer blob) {
    plan = new BatchPlan(format, capacity);
    int required = BatchPlan.maxBytes(format, capacity);
    if (blob.capacity() < required) {
      throw new IllegalArgumentException(
          "The buffer holds " + blob.capacity() + " bytes, but the batch needs " + required);
    }
    this.blob = blob.order(ByteOrder.LITTLE_ENDIAN);
  }

  /** ダイレクトバッファに書くバッチを作る。 */
  public static HostBatch direct(InputFormat format, BatchPlan.Capacity capacity) {
    return new HostBatch(
        format, capacity, ByteBuffer.allocateDirect(BatchPlan.maxBytes(format, capacity)));
  }

  public BatchPlan plan() {
    return plan;
  }

  /** 入力のバッファ。使うのは先頭から {@link BatchPlan#bytes} バイトで、position と limit は使わない。 */
  public ByteBuffer blob() {
    return blob;
  }
}
