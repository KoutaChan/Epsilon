package com.epsilon.prism.train.compare;

import com.epsilon.prism.train.run.BinaryFiles;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.util.List;
import java.util.Optional;
import java.util.zip.CRC32C;
import java.util.zip.DataFormatException;
import java.util.zip.Deflater;
import java.util.zip.Inflater;

/**
 * 比較をまとめた 1 つの組のファイル。固定の欄と観測は、似た値が続くように、件をまたいで同じ位置の値を並べてから圧縮する。
 *
 * <p>読む側は 1 つを使い回す。{@link #read} のたびに、前の組の中身は消える。
 */
public final class CohortFile implements AutoCloseable {

  /** 件数、開いた時のバイト数、席の数、検査の値の順。 */
  private static final int HEAD = 4 * Integer.BYTES;

  private static final int CHECKSUM = HEAD - Integer.BYTES;

  /** 開いた時の大きさの上限。 */
  private static final int MAX_BYTES = 1 << 28;

  private static final int COMPRESSION = 5;

  /**
   * ファイルの先頭だけから分かる事。
   *
   * @param rows 件数
   * @param bytes ファイルのバイト数
   */
  public record Header(int rows, int bytes) {}

  private final Inflater inflater = new Inflater();
  private ByteBuffer packed = ByteBuffer.allocate(0);
  private ByteBuffer columns = packed;
  private ByteBuffer rows = packed;

  /** 件ごとの始まりと、最後の件の終わり。 */
  private int[] starts = new int[1];

  private int size;
  private int seats;

  /** 中身を開かずに、件数と大きさを読む。 */
  public static Header header(Path path) throws IOException {
    try (var in = FileChannel.open(path)) {
      var head = ByteBuffer.allocate(HEAD);
      BinaryFiles.fill(in, head);
      BinaryFiles.require(head.getInt(0) >= 0 && in.size() <= bound(MAX_BYTES), "Invalid cohort");
      return new Header(head.getInt(0), (int) in.size());
    }
  }

  /** 受け取る時に、展開せずに席の数とファイル全体の検査値を確かめる。空の組や壊れた組なら空。 */
  public static Optional<Header> verify(Path path, int seats) throws IOException {
    try (var in = FileChannel.open(path)) {
      long bytes = in.size();
      if (bytes <= HEAD || bytes > bound(MAX_BYTES)) return Optional.empty();
      var head = ByteBuffer.allocate(HEAD);
      BinaryFiles.fill(in, head);
      int count = head.getInt(0);
      int raw = head.getInt(Integer.BYTES);
      if (count <= 0
          || raw < (long) count * Comparison.FIELDS
          || raw > MAX_BYTES
          || head.getInt(2 * Integer.BYTES) != seats) {
        return Optional.empty();
      }
      var crc = new CRC32C();
      crc.update(head.slice(0, CHECKSUM));
      var block = ByteBuffer.allocate((int) Math.min(bytes - HEAD, 1 << 16));
      while (in.read(block) >= 0) {
        crc.update(block.flip());
        block.clear();
      }
      if ((int) crc.getValue() != head.getInt(CHECKSUM)) return Optional.empty();
      return Optional.of(new Header(count, (int) bytes));
    }
  }

  public static void write(Path target, int seats, List<Comparison> comparisons)
      throws IOException {
    ByteBuffer columns = columns(comparisons);
    var file = ByteBuffer.allocate(bound(columns.limit()));
    file.putInt(comparisons.size()).putInt(columns.limit()).putInt(seats).putInt(0);
    var deflater = new Deflater(COMPRESSION);
    try {
      deflater.setInput(columns);
      deflater.finish();
      deflater.deflate(file);
      if (!deflater.finished()) throw new IllegalStateException("The cohort did not shrink");
    } finally {
      deflater.end();
    }
    file.flip();
    BinaryFiles.write(target, file.putInt(CHECKSUM, checksum(file)));
  }

  private static ByteBuffer columns(List<Comparison> comparisons) {
    long bytes = comparisons.stream().mapToLong(Comparison::bytes).sum();
    if (bytes > MAX_BYTES) {
      throw new IllegalArgumentException("A cohort of " + bytes + " bytes is too large");
    }
    int count = comparisons.size();
    var columns = ByteBuffer.allocate((int) bytes);
    var fields = ByteBuffer.allocate(Comparison.FIELDS);
    int longest = 0;
    for (int i = 0; i < count; i++) {
      Comparison comparison = comparisons.get(i);
      comparison.writeFields(fields.clear());
      for (int k = 0; k < Comparison.FIELDS; k++) columns.put(k * count + i, fields.get(k));
      longest = Math.max(longest, comparison.observation().length);
    }
    columns.position(Comparison.FIELDS * count);
    for (int word = 0; word < longest; word++) {
      for (Comparison comparison : comparisons) {
        long[] observation = comparison.observation();
        if (word < observation.length) columns.putLong(observation[word]);
      }
    }
    for (Comparison comparison : comparisons) comparison.writeResults(columns);
    return columns.flip();
  }

  /** 圧縮で縮まない中身でも収まる大きさ。 */
  private static int bound(int raw) {
    return HEAD + raw + raw / 100 + 64;
  }

  private static int checksum(ByteBuffer file) {
    var crc = new CRC32C();
    crc.update(file.slice(0, CHECKSUM));
    crc.update(file.slice(HEAD, file.limit() - HEAD));
    return (int) crc.getValue();
  }

  /** 1 つの組を開く。壊れたファイルは {@link IOException} にする。 */
  public void read(Path path) throws IOException {
    try (var in = FileChannel.open(path)) {
      BinaryFiles.require(
          in.size() > HEAD && in.size() <= bound(MAX_BYTES), "Invalid cohort size: " + path);
      packed = reserve(packed, (int) in.size());
      BinaryFiles.fill(in, packed);
    }
    packed.flip();
    BinaryFiles.require(
        checksum(packed) == packed.getInt(CHECKSUM), "The cohort is damaged: " + path);
    size = packed.getInt();
    columns = reserve(columns, packed.getInt());
    seats = packed.getInt();
    inflater.reset();
    inflater.setInput(packed.position(HEAD));
    try {
      inflater.inflate(columns);
    } catch (DataFormatException failure) {
      throw new IOException("The cohort is damaged: " + path, failure);
    }
    BinaryFiles.require(
        !columns.hasRemaining() && inflater.getRemaining() == 0, "The cohort is damaged: " + path);
    unpack(columns.flip());
  }

  private static ByteBuffer reserve(ByteBuffer buffer, int bytes) {
    ByteBuffer enough =
        buffer.capacity() >= bytes ? buffer : ByteBuffer.allocate(bytes + bytes / 8);
    return enough.clear().limit(bytes);
  }

  /** 観測の長さから件ごとの位置を決め、欄と結果を戻してから、観測を語の順に戻す。 */
  private void unpack(ByteBuffer in) {
    rows = reserve(rows, in.limit());
    if (starts.length <= size) starts = new int[size + 1];
    int observations = Comparison.FIELDS * size;
    int result = observations;
    int longest = 0;
    for (int i = 0; i < size; i++) {
      int words = words(in, i);
      result += Long.BYTES * words;
      longest = Math.max(longest, words);
    }
    for (int i = 0; i < size; i++) {
      int start = rows.position();
      starts[i] = start;
      for (int k = 0; k < Comparison.FIELDS; k++) rows.put(in.get(k * size + i));
      int bytes = Comparison.resultBytes(rows.get(start + Comparison.ACTIONS), seats);
      rows.position(rows.position() + Long.BYTES * words(in, i));
      rows.put(in.slice(result, bytes));
      result += bytes;
    }
    starts[size] = rows.position();
    in.position(observations);
    for (int word = 0; word < longest; word++) {
      for (int i = 0; i < size; i++) {
        if (word < words(in, i)) {
          rows.putLong(starts[i] + Comparison.FIELDS + Long.BYTES * word, in.getLong());
        }
      }
    }
  }

  /** i 件目の観測の語数。最初の欄の上位と下位のバイトが、それぞれ 1 つの列になっている。 */
  private int words(ByteBuffer columns, int i) {
    return (columns.get(i) & 0xff) << Byte.SIZE | columns.get(size + i) & 0xff;
  }

  /** 開いている組の件数。 */
  public int size() {
    return size;
  }

  /** 開いている組の i 件目。 */
  public Comparison get(int i) {
    return Comparison.read(rows.slice(starts[i], starts[i + 1] - starts[i]), seats);
  }

  /**
   * 開いている組の i 件目を、{@link Comparison#read} で読める列のまま写す。
   *
   * @param reuse 大きさが足りれば使い回す列。無ければ null
   */
  public ByteBuffer copy(int i, ByteBuffer reuse) {
    int bytes = starts[i + 1] - starts[i];
    ByteBuffer to =
        reuse != null && reuse.capacity() >= bytes ? reuse : ByteBuffer.allocate(bytes + bytes / 4);
    return to.clear().put(rows.array(), starts[i], bytes).flip();
  }

  @Override
  public void close() {
    inflater.end();
  }
}
