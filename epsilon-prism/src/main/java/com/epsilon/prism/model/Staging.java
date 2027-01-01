package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import com.epsilon.agent.runtime.PinnedUploads;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;
import java.util.function.BiFunction;

/**
 * ホストで作った小さな配列を、要素の型ごとに 1 本にまとめてデバイスへ送る。載せた領域は、送った配列の切り出しになる。
 *
 * <p>載せた値は、送り終えるまで変えない。
 */
public final class Staging {

  /** 載せた領域。{@link #send} の後に配列を読む。 */
  public static final class Section {

    private final DataType type;
    private final Object values;
    private final int offset;
    private final Shape shape;
    private NDArray array;

    private Section(DataType type, Object values, int offset, Shape shape) {
      this.type = type;
      this.values = values;
      this.offset = offset;
      this.shape = shape;
    }

    /**
     * 送った配列。形は載せたときの形。
     *
     * @throws IllegalStateException まだ送っていないとき
     */
    public NDArray array() {
      if (array == null) throw new IllegalStateException("The section has not been sent");
      return array;
    }

    private void write(ByteBuffer buffer) {
      switch (values) {
        case long[] longs -> buffer.asLongBuffer().put(offset, longs);
        case int[] ints -> buffer.asIntBuffer().put(offset, ints);
        case float[] floats -> buffer.asFloatBuffer().put(offset, floats);
        case boolean[] flags -> {
          for (int i = 0; i < flags.length; i++) buffer.put(offset + i, (byte) (flags[i] ? 1 : 0));
        }
        case ByteBuffer bytes ->
            buffer.put(offset * type.getNumOfBytes(), bytes, bytes.position(), bytes.remaining());
        default -> throw new AssertionError(values.getClass());
      }
    }
  }

  private final List<Section> sections = new ArrayList<>();
  private final Map<DataType, Integer> lengths = new EnumMap<>(DataType.class);

  /** INT64 の領域を載せる。 */
  public Section add(long[] values, Shape shape) {
    return add(DataType.INT64, values, values.length, shape);
  }

  /** INT32 の領域を載せる。 */
  public Section add(int[] values, Shape shape) {
    return add(DataType.INT32, values, values.length, shape);
  }

  /** FP32 の領域を載せる。 */
  public Section add(float[] values, Shape shape) {
    return add(DataType.FLOAT32, values, values.length, shape);
  }

  /** BOOLEAN の領域を載せる。 */
  public Section add(boolean[] values, Shape shape) {
    return add(DataType.BOOLEAN, values, values.length, shape);
  }

  /** ネイティブのバイト順に並んだ値の領域を載せる。今の位置から、残りの全てを読む。 */
  public Section add(ByteBuffer bytes, DataType type, Shape shape) {
    return add(type, bytes.slice(), bytes.remaining() / type.getNumOfBytes(), shape);
  }

  private Section add(DataType type, Object values, int length, Shape shape) {
    if (length == 0 || shape.size() != length) {
      throw new IllegalArgumentException("Invalid section " + shape + " of " + length);
    }
    int offset = lengths.getOrDefault(type, 0);
    lengths.put(type, offset + length);
    var section = new Section(type, values, offset, shape);
    sections.add(section);
    return section;
  }

  /**
   * 載せた領域を、同期で送る。
   *
   * @param manager 送った配列を付けるマネージャー
   */
  public void send(NDManager manager) {
    send(
        (type, length) -> {
          ByteBuffer buffer = manager.allocateDirect(length * type.getNumOfBytes());
          write(type, buffer);
          return manager.create(buffer.rewind(), new Shape(length), type);
        });
  }

  /**
   * 載せた領域を、転送用のバッファを通して同期で送る。
   *
   * @param uploads 呼び出したスレッドが使う、転送用のバッファ
   * @param manager 送った配列を付けるマネージャー
   */
  public void send(PinnedUploads uploads, NDManager manager) {
    send(
        (type, length) ->
            uploads.send(manager, type, new Shape(length), buffer -> write(type, buffer)));
  }

  /**
   * @param transfer 型と要素の数から、その型の領域を全て送った配列を作る関数
   */
  private void send(BiFunction<DataType, Integer, NDArray> transfer) {
    var arrays = new EnumMap<DataType, NDArray>(DataType.class);
    lengths.forEach((type, length) -> arrays.put(type, transfer.apply(type, length)));
    for (Section section : sections) {
      NDArray all = arrays.get(section.type);
      long length = section.shape.size();
      section.array =
          (length == all.size()
                  ? all
                  : all.get(new NDIndex("{}:{}", section.offset, section.offset + length)))
              .reshape(section.shape);
    }
  }

  private void write(DataType type, ByteBuffer buffer) {
    for (Section section : sections) if (section.type == type) section.write(buffer);
  }
}
