package com.epsilon.reviewer.store;

import java.io.BufferedOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.channels.Channels;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.zip.Deflater;
import java.util.zip.GZIPOutputStream;

/** 新しく作って書くファイル。閉じるときにディスクに同期する。 */
final class StoredFile extends OutputStream {
  private static final int BUFFER = 64 * 1024;

  private final FileChannel channel;
  private final OutputStream out;

  private StoredFile(FileChannel channel) {
    this.channel = channel;
    out = new BufferedOutputStream(Channels.newOutputStream(channel), BUFFER);
  }

  static void write(Path path, byte[] bytes) throws IOException {
    try (OutputStream file = create(path)) {
      file.write(bytes);
    }
  }

  /** レベル 9 の gzip で書くストリームを開く。 */
  static OutputStream gzip(Path path) throws IOException {
    return new GZIPOutputStream(create(path), BUFFER) {
      {
        def.setLevel(Deflater.BEST_COMPRESSION);
      }
    };
  }

  private static StoredFile create(Path path) throws IOException {
    return new StoredFile(
        FileChannel.open(path, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE));
  }

  @Override
  public void write(int value) throws IOException {
    out.write(value);
  }

  @Override
  public void write(byte[] bytes, int offset, int length) throws IOException {
    out.write(bytes, offset, length);
  }

  @Override
  public void close() throws IOException {
    try (channel) {
      if (!channel.isOpen()) return;
      out.flush();
      channel.force(true);
    }
  }
}
