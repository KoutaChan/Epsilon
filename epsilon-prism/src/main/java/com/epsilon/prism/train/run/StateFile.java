package com.epsilon.prism.train.run;

import com.epsilon.base.io.AtomicFiles;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInput;
import java.io.DataInputStream;
import java.io.DataOutput;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.zip.CRC32C;
import java.util.zip.CheckedInputStream;
import java.util.zip.CheckedOutputStream;

/** 学習を続きから始めるための状態のファイル。書いた順に読む値の列で、最後に検査の値が付く。 */
public final class StateFile {

  private static final int BUFFER = 1 << 20;

  /** 状態を書く処理。 */
  @FunctionalInterface
  public interface Writer {
    void write(DataOutput out) throws IOException;
  }

  /** 状態を、書いた順に読む処理。 */
  @FunctionalInterface
  public interface Reader {
    void read(DataInput in) throws IOException;
  }

  private StateFile() {}

  /** 更新のプロセスだけが書く。書き終えてから名前を付け、電源が落ちても前か後のどちらかの状態が残るようにする。 */
  public static void write(Path target, Writer writer) throws IOException {
    AtomicFiles.replaceExclusive(
        target,
        file -> {
          var checked = new CheckedOutputStream(file, new CRC32C());
          var out = new DataOutputStream(new BufferedOutputStream(checked, BUFFER));
          writer.write(out);
          out.flush();
          out.writeLong(checked.getChecksum().getValue());
          out.flush();
        });
  }

  /** 途中で切れたか、壊れている状態は {@link IOException} にする。先頭の一部だけを読んで終えてもよい。 */
  public static void read(Path source, Reader reader) throws IOException {
    verify(source);
    try (var file = new BufferedInputStream(Files.newInputStream(source), BUFFER)) {
      reader.read(new DataInputStream(file));
    }
  }

  /** 中身を使い始める前に、ファイルの全体を確かめる。 */
  private static void verify(Path source) throws IOException {
    long content = Files.size(source) - Long.BYTES;
    BinaryFiles.require(content >= 0, "The training state ends early: " + source);
    try (var file = new BufferedInputStream(Files.newInputStream(source), BUFFER)) {
      var checked = new CheckedInputStream(file, new CRC32C());
      checked.skipNBytes(content);
      long expected = checked.getChecksum().getValue();
      BinaryFiles.require(
          new DataInputStream(file).readLong() == expected,
          "The training state is damaged: " + source);
    }
  }

  /** 長さを先に書いて、列の値を続ける。 */
  public static void writeFloats(DataOutput out, float[] values) throws IOException {
    out.writeInt(values.length);
    var bytes = ByteBuffer.allocate(BUFFER);
    for (int from = 0; from < values.length; from += BUFFER / Float.BYTES) {
      int count = Math.min(BUFFER / Float.BYTES, values.length - from);
      bytes.asFloatBuffer().put(values, from, count);
      out.write(bytes.array(), 0, Float.BYTES * count);
    }
  }

  /**
   * {@link #writeFloats} の列を読む。
   *
   * @param length 期待する長さ
   */
  public static float[] readFloats(DataInput in, int length) throws IOException {
    int written = in.readInt();
    BinaryFiles.require(
        written == length, "Expected " + length + " values in the training state, got " + written);
    var values = new float[length];
    var bytes = ByteBuffer.allocate(BUFFER);
    for (int from = 0; from < length; from += BUFFER / Float.BYTES) {
      int count = Math.min(BUFFER / Float.BYTES, length - from);
      in.readFully(bytes.array(), 0, Float.BYTES * count);
      bytes.asFloatBuffer().get(values, from, count);
    }
    return values;
  }
}
