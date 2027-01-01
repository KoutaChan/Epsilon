package com.epsilon.prism.train.learn;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import com.epsilon.agent.runtime.PinnedUploads;
import com.epsilon.prism.model.Staging;
import java.nio.ByteBuffer;
import java.util.List;

/**
 * 1 束のイベントを、中身（フィールドと数値）が同じ物どうしでまとめた表。更新しないイベントは、中身ごとに 1 度だけ計算すればよい。ホストで作り、{@link #send}
 * の後にデバイスの配列を読む。
 *
 * <p>番号は、2 つ以上のイベントが持つ中身を先に、どちらの組も、初めて出た順に付ける。
 */
final class EventGroups {
  /** イベントごとの中身の番号、勾配を書く行、繰り返す中身ごとの勾配の始まり。 */
  record Index(
      int count,
      int repeated,
      NDArray fields,
      NDArray scalars,
      NDArray numbers,
      NDArray places,
      NDArray starts) {}

  /** イベントごとに width バイトずつ続けて並ぶ値。 */
  private record Rows(ByteBuffer bytes, int width) {
    /** at から 8 バイトまでの値。イベントの終わりより後は 0。 */
    private long word(int row, int at) {
      int from = row * width + at;
      int count = Math.min(width - at, Long.BYTES);
      if (count == Long.BYTES) return bytes.getLong(from);
      long word = 0;
      for (int i = 0; i < count; i++) word = word << Byte.SIZE | bytes.get(from + i) & 0xff;
      return word;
    }

    long hash(int row, long hash) {
      for (int at = 0; at < width; at += Long.BYTES) {
        hash = (hash ^ word(row, at)) * 0x9E3779B97F4A7C15L;
        hash ^= hash >>> 32;
      }
      return hash;
    }

    boolean same(int a, int b) {
      for (int at = 0; at < width; at += Long.BYTES) if (word(a, at) != word(b, at)) return false;
      return true;
    }

    /** rows の順に並べた写し。 */
    ByteBuffer select(int[] rows, int count) {
      var target = ByteBuffer.allocate(count * width);
      for (int i = 0; i < count; i++) target.put(i * width, bytes, rows[i] * width, width);
      return target;
    }
  }

  /** 中身の数と、そのうち 2 つ以上のイベントが持つ物の数。 */
  private final int count;

  private final int repeated;

  private final Staging staging = new Staging();

  /** 送る表。並びは {@link Index} と同じ。イベントが無ければ空。 */
  private final List<Staging.Section> sections;

  /**
   * @param fields イベントごとに続けて並ぶ、フィールド（U8）
   * @param scalars イベントごとに続けて並ぶ、数値（BF16）
   * @param events イベントの数
   */
  EventGroups(ByteBuffer fields, ByteBuffer scalars, int events) {
    if (events == 0) {
      count = repeated = 0;
      sections = List.of();
      return;
    }
    var kinds = new Rows(fields, fields.capacity() / events);
    var values = new Rows(scalars, scalars.capacity() / events);
    int[] numbers = new int[events];
    int[] places = new int[events];
    // 初めて出た順の番号ごとの、初めて出たイベントと、それを持つイベントの数。
    int[] first = new int[events];
    int[] uses = new int[events];
    // 中身を引く表。値は番号に 1 を足した物で、0 は空き。
    int[] table = new int[Integer.highestOneBit(events) * 4];
    int found = 0;
    int shared = 0;
    for (int e = 0; e < events; e++) {
      int slot = (int) values.hash(e, kinds.hash(e, 0)) & table.length - 1;
      while (table[slot] != 0) {
        int own = first[table[slot] - 1];
        if (kinds.same(own, e) && values.same(own, e)) break;
        slot = slot + 1 & table.length - 1;
      }
      if (table[slot] == 0) {
        first[found] = e;
        table[slot] = ++found;
      }
      numbers[e] = table[slot] - 1;
      if (++uses[numbers[e]] == 2) shared++;
    }
    count = found;
    repeated = shared;
    int[] order = new int[count];
    int[] samples = new int[count];
    int[] starts = new int[repeated + 1];
    int several = 0;
    int single = repeated;
    int row = count;
    for (int c = 0; c < count; c++) {
      order[c] = uses[c] > 1 ? several++ : single++;
      samples[order[c]] = first[c];
      if (uses[c] == 1) continue;
      starts[order[c]] = row;
      row += uses[c];
    }
    starts[repeated] = row;
    int[] next = starts.clone();
    for (int e = 0; e < events; e++) {
      numbers[e] = order[numbers[e]];
      places[e] = numbers[e] < repeated ? next[numbers[e]]++ : numbers[e];
    }
    sections =
        List.of(
            stage(kinds, samples, DataType.UINT8),
            stage(values, samples, DataType.BFLOAT16),
            staging.add(numbers, new Shape(events)),
            staging.add(places, new Shape(events)),
            staging.add(starts, new Shape(starts.length)));
  }

  private Staging.Section stage(Rows rows, int[] samples, DataType kind) {
    int columns = rows.width() / kind.getNumOfBytes();
    return staging.add(rows.select(samples, count), kind, new Shape(count, columns));
  }

  /** 表を同期で送る。 */
  void send(PinnedUploads uploads, NDManager manager) {
    staging.send(uploads, manager);
  }

  /** 送った表。 */
  Index index() {
    if (count == 0) return new Index(0, 0, null, null, null, null, null);
    var arrays = sections.stream().map(Staging.Section::array).toList();
    return new Index(
        count, repeated, arrays.get(0), arrays.get(1), arrays.get(2), arrays.get(3), arrays.get(4));
  }
}
