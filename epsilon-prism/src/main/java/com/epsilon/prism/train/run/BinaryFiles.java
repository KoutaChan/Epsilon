package com.epsilon.prism.train.run;

import com.epsilon.base.io.AtomicFiles;
import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;

/** 学習のプロセスどうしが受け渡す、バイト列のファイルの読み書き。 */
public final class BinaryFiles {

  private BinaryFiles() {}

  /** 別の名前で書き終えてから、目的の名前にする。読む側は、書きかけの中身を見ない。 */
  public static void write(Path target, ByteBuffer... parts) throws IOException {
    Path pending = AtomicFiles.createTemporary(target);
    try {
      try (var out = FileChannel.open(pending, StandardOpenOption.WRITE)) {
        for (ByteBuffer part : parts) {
          while (part.hasRemaining()) out.write(part);
        }
      }
      Files.move(
          pending, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
    } catch (IOException failure) {
      Files.deleteIfExists(pending);
      throw failure;
    }
  }

  /** ファイルの全体を読む。 */
  public static ByteBuffer read(Path source) throws IOException {
    try (var in = FileChannel.open(source)) {
      var data = ByteBuffer.allocate(Math.toIntExact(in.size()));
      fill(in, data);
      return data.flip();
    }
  }

  /** 残りが埋まるまで読む。 */
  public static void fill(FileChannel in, ByteBuffer to) throws IOException {
    while (to.hasRemaining()) {
      if (in.read(to) < 0) throw new EOFException("The file ends early");
    }
  }

  /** ファイルの中身が形式に合わなければ、呼び出し側の誤りとは区別して {@link IOException} を投げる。 */
  public static void require(boolean valid, String message) throws IOException {
    if (!valid) throw new IOException(message);
  }
}
