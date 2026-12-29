package com.epsilon.reviewer.store;

import com.epsilon.reviewer.document.ResultMeta;
import java.io.Closeable;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.file.Path;

/** 保存している途中の 1 件。{@link #commit} せずに閉じると、書いたものを捨てる。 */
public final class ResultDraft implements Closeable {
  private final ResultStore store;
  private final Path folder;
  private final OutputStream document;

  ResultDraft(ResultStore store, Path folder) throws IOException {
    this.store = store;
    this.folder = folder;
    document = StoredFile.gzip(folder.resolve(DataDirectory.DOCUMENT));
  }

  /** 文書を書くストリーム。gzip で圧縮して書く。 */
  public OutputStream document() {
    return document;
  }

  /**
   * 文書を閉じ、牌譜と見出しを書いて確定する。
   *
   * @param record 元の牌譜。gzip ならそのまま、それ以外は圧縮して置く
   */
  public void commit(ResultMeta meta, byte[] record) throws IOException {
    document.close();
    Path target = folder.resolve(DataDirectory.RECORD);
    if (gzipped(record)) StoredFile.write(target, record);
    else
      try (OutputStream out = StoredFile.gzip(target)) {
        out.write(record);
      }
    IndexEntry.write(folder, meta);
    store.publish(folder, meta);
  }

  private static boolean gzipped(byte[] bytes) {
    return bytes.length >= 2 && bytes[0] == (byte) 0x1f && bytes[1] == (byte) 0x8b;
  }

  @Override
  public void close() {
    try {
      document.close();
    } catch (IOException ignored) {
      // 捨てる文書は、最後まで書けなくてもよい。
    }
    DataDirectory.discard(folder);
  }
}
