package com.epsilon.reviewer;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.List;

/** テストの間だけ使う一時フォルダー。閉じると、中身ごと消す。 */
public record TestFolder(Path path) implements AutoCloseable {
  public static TestFolder create() {
    try {
      return new TestFolder(Files.createTempDirectory("reviewer-test-"));
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    }
  }

  /** ファイルを書く。途中のフォルダーは、無ければ作る。 */
  public Path write(String name, byte[] content) {
    try {
      Path file = path.resolve(name);
      Files.createDirectories(file.getParent());
      return Files.write(file, content);
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    }
  }

  public Path write(String name, String content) {
    return write(name, content.getBytes(StandardCharsets.UTF_8));
  }

  /** フォルダーの直下にある物の名前（名前の順）。 */
  public List<String> names(String folder) {
    try (var entries = Files.list(path.resolve(folder))) {
      return entries.map(entry -> entry.getFileName().toString()).sorted().toList();
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    }
  }

  @Override
  public void close() {
    try (var paths = Files.walk(path)) {
      for (Path entry : paths.sorted(Comparator.reverseOrder()).toList()) Files.delete(entry);
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    }
  }
}
