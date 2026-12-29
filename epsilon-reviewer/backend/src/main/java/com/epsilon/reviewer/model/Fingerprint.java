package com.epsilon.reviewer.model;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/** チェックポイントが起動時から変わっていないかを、中身を読まずに確かめるための値。 */
record Fingerprint(List<Entry> files) {
  /**
   * @param size 大きさ（バイト）
   * @param modified 更新時刻（ミリ秒）
   */
  record Entry(String path, long size, long modified) {}

  /** @throws IOException ふつうのフォルダーでないか、シンボリックリンクを含むか、ファイルが 1 つも無い */
  static Fingerprint of(Path checkpoint) throws IOException {
    if (Files.isSymbolicLink(checkpoint) || !Files.isDirectory(checkpoint))
      throw new IOException("Checkpoint must be a regular directory.");
    List<Entry> files = new ArrayList<>();
    try (var walk = Files.walk(checkpoint)) {
      for (Path path : walk.sorted().toList()) {
        if (Files.isSymbolicLink(path))
          throw new IOException("Symbolic links are not allowed inside a checkpoint.");
        if (Files.isRegularFile(path))
          files.add(
              new Entry(
                  checkpoint.relativize(path).toString(),
                  Files.size(path),
                  Files.getLastModifiedTime(path).toMillis()));
      }
    }
    if (files.isEmpty()) throw new IOException("Checkpoint contains no files.");
    return new Fingerprint(files);
  }
}
