package com.epsilon.prism.train.replay;

import com.epsilon.prism.train.compare.CohortFile;
import com.epsilon.prism.train.compare.Comparison;
import com.epsilon.prism.train.run.BinaryFiles;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.SplittableRandom;
import java.util.function.IntFunction;

/** 1 本のネットワークが開いた組の、まだ読んでいない比較。一様に混ぜて取り出す。 */
final class ReplayPool implements AutoCloseable {

  private static final int INITIAL = 1 << 16;

  /** 開いた組。 */
  static final class Opened {
    final Cohort cohort;
    final Path path;

    /** そのネットワークが初めて読む組か。 */
    final boolean fresh;

    private int left;

    Opened(Cohort cohort, Path path, boolean fresh) {
      this.cohort = cohort;
      this.path = path;
      this.fresh = fresh;
    }
  }

  /** 1 件の比較。取り出すまで、組のファイルの列のまま置く。 */
  private static final class Slot {
    private Opened source;
    private int row;
    private ByteBuffer data;
  }

  private final int seats;
  private final CohortFile file = new CohortFile();
  private final Set<Cohort> open = new HashSet<>();
  private Slot[] slots = new Slot[INITIAL];
  private int size;

  ReplayPool(int seats) {
    this.seats = seats;
  }

  /** まだ読んでいない件数。 */
  int size() {
    return size;
  }

  private void open(Opened source) throws IOException {
    read(source);
    for (int row = 0; row < file.size(); row++) fill(append(source, row));
  }

  private void read(Opened source) throws IOException {
    file.read(source.path);
    BinaryFiles.require(
        file.size() == source.cohort.rows, "The cohort changed after it arrived: " + source.path);
  }

  private void fill(Slot slot) {
    slot.data = file.copy(slot.row, slot.data);
  }

  private Slot append(Opened source, int row) {
    if (size == slots.length) slots = Arrays.copyOf(slots, 2 * size);
    if (slots[size] == null) slots[size] = new Slot();
    Slot slot = slots[size++];
    slot.source = source;
    slot.row = row;
    if (source.left++ == 0) open.add(source.cohort);
    return slot;
  }

  /**
   * 組を開いて足してから、count 件を取り出す。
   *
   * @param finished 最後の比較を取り出した組を足す
   */
  Draw draw(List<Opened> opening, int count, SplittableRandom random, List<Cohort> finished) {
    try {
      for (Opened source : opening) open(source);
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    }
    var rows = new Comparison[count];
    var fresh = new boolean[count];
    for (int i = 0; i < count; i++) {
      Slot slot = remove(random.nextInt(size));
      rows[i] = Comparison.read(slot.data, seats);
      fresh[i] = slot.source.fresh;
      if (--slot.source.left == 0) {
        open.remove(slot.source.cohort);
        finished.add(slot.source.cohort);
      }
      slot.source = null;
    }
    return new Draw(rows, fresh);
  }

  /** 最後の比較を空いた所へ移す。使い終えた置き場は、次に開く時に使い回す。 */
  private Slot remove(int i) {
    Slot slot = slots[i];
    slots[i] = slots[--size];
    slots[size] = slot;
    return slot;
  }

  /** 保存後にファイルが消えた時の復元と同じく、残す比較の並びを変えずに詰める。 */
  void discard(Cohort cohort) {
    if (!open.remove(cohort)) return;
    int kept = 0;
    for (int i = 0; i < size; i++) {
      Slot slot = slots[i];
      if (slot.source.cohort == cohort) {
        slot.source = null;
      } else {
        slots[i] = slots[kept];
        slots[kept++] = slot;
      }
    }
    size = kept;
  }

  /** まだ引いていない比較を並びも含めて書く。 */
  void write(DataOutput out) throws IOException {
    out.writeInt(size);
    for (int i = 0; i < size; i++) {
      Slot slot = slots[i];
      out.writeInt(slot.source.cohort.number);
      out.writeInt(slot.row);
    }
  }

  /**
   * 書いた時と同じ並びに戻す。
   *
   * @param sources 番号の組を開く処理。もう無い組なら null
   */
  void restore(DataInput in, IntFunction<Opened> sources) throws IOException {
    int count = in.readInt();
    Map<Integer, List<Slot>> byCohort = new LinkedHashMap<>();
    Map<Integer, Opened> opened = new LinkedHashMap<>();
    for (int i = 0; i < count; i++) {
      int number = in.readInt();
      int row = in.readInt();
      if (!opened.containsKey(number)) opened.put(number, sources.apply(number));
      Opened source = opened.get(number);
      if (source == null) continue;
      byCohort.computeIfAbsent(number, key -> new ArrayList<>()).add(append(source, row));
    }
    for (var entry : byCohort.entrySet()) {
      read(opened.get(entry.getKey()));
      entry.getValue().forEach(this::fill);
    }
  }

  @Override
  public void close() {
    file.close();
  }
}
