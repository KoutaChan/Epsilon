package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import com.epsilon.prism.input.BatchPlan;
import com.epsilon.prism.input.HostBatch;
import com.epsilon.prism.input.InputBlob.Axis;
import com.epsilon.prism.input.InputBlob.Element;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputFormat;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Collections;
import java.util.EnumMap;
import java.util.Map;

/**
 * デバイスに置いた 1 バッチの入力。領域 {@link Tensor} ごとの配列 [軸の件数, 幅] で、行・席・牌・イベントの並びは {@link BatchPlan} が決める。
 *
 * @param rows 行の数
 * @param events イベントのトークンの数
 * @param transitions 遷移の数
 * @param actions 手の数
 */
public record InputTensors(
    InputFormat format,
    int rows,
    int events,
    int transitions,
    int actions,
    Map<Tensor, NDArray> arrays) {

  static {
    // バッチはリトルエンディアンで書き、配列はネイティブのバイト順で読む。
    if (ByteOrder.nativeOrder() != ByteOrder.LITTLE_ENDIAN) {
      throw new IllegalStateException("PRISM batches need a little-endian machine");
    }
  }

  /** 計画を確定したバッチを送る。CPU の配列はバッチのメモリを指すので、配列を閉じるまでバッチを使い回さない。 */
  static InputTensors send(NDManager manager, HostBatch batch) {
    BatchPlan plan = batch.plan();
    Map<Tensor, ByteBuffer> sections = new EnumMap<>(Tensor.class);
    for (Tensor tensor : Tensor.values()) {
      int bytes =
          plan.count(tensor.axis()) * plan.format().width(tensor) * tensor.element().bytes();
      sections.put(tensor, batch.blob().slice(plan.offset(tensor), bytes));
    }
    return send(
        manager,
        plan.format(),
        plan.rows(),
        plan.count(Axis.EVENT),
        plan.count(Axis.TRANSITION),
        plan.count(Axis.ACTION),
        sections);
  }

  /** ホストの領域を送る。どの領域も、位置 0 から件数の分だけ読む。 */
  public static InputTensors send(
      NDManager manager,
      InputFormat format,
      int rows,
      int events,
      int transitions,
      int actions,
      Map<Tensor, ByteBuffer> sections) {
    var arrays = new EnumMap<Tensor, NDArray>(Tensor.class);
    for (Tensor tensor : Tensor.values()) {
      int count = BatchPlan.count(format, tensor.axis(), rows, events, transitions, actions);
      ByteBuffer section = sections.get(tensor).duplicate().order(ByteOrder.LITTLE_ENDIAN);
      arrays.put(
          tensor,
          manager.create(section, new Shape(count, format.width(tensor)), type(tensor.element())));
    }
    return new InputTensors(
        format, rows, events, transitions, actions, Collections.unmodifiableMap(arrays));
  }

  public NDArray get(Tensor tensor) {
    return arrays.get(tensor);
  }

  /** 配列を別のマネージャーへ移す。 */
  public void attach(NDManager owner) {
    for (NDArray array : arrays.values()) array.attach(owner);
  }

  private static DataType type(Element element) {
    return switch (element) {
      case U8 -> DataType.UINT8;
      case BF16 -> DataType.BFLOAT16;
      case FP32 -> DataType.FLOAT32;
      case I32 -> DataType.INT32;
    };
  }
}
