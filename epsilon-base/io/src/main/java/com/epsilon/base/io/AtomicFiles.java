package com.epsilon.base.io;

import java.io.IOException;
import java.io.OutputStream;
import java.nio.channels.FileChannel;
import java.nio.file.FileSystems;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.nio.file.attribute.PosixFilePermissions;
import java.util.function.Predicate;
import java.util.regex.Pattern;

/** 完成したファイルを同じディレクトリ内で原子的に公開する。 */
public final class AtomicFiles {
  private static final boolean POSIX =
      FileSystems.getDefault().supportedFileAttributeViews().contains("posix");

  private static final Pattern TEMPORARY =
      Pattern.compile("\\.(.+)\\.p([1-9]\\d{0,9})\\.\\d+\\.tmp");

  private AtomicFiles() {}

  @FunctionalInterface
  public interface Writer {
    void write(OutputStream stream) throws IOException;
  }

  public static void replace(Path target, Writer writer) throws IOException {
    Path destination = target.toAbsolutePath().normalize();
    createDirectories(destination.getParent());
    replace(destination, createTemporary(destination), writer);
  }

  /** 書き手が 1 つに限られる時だけ使う。途中で止まっても、次に同じ一時ファイルを使う。 */
  public static void replaceExclusive(Path target, Writer writer) throws IOException {
    Path destination = target.toAbsolutePath().normalize();
    createDirectories(destination.getParent());
    Path temporary = destination.resolveSibling("." + destination.getFileName() + ".tmp");
    Files.deleteIfExists(temporary);
    if (POSIX) {
      var permissions = PosixFilePermissions.fromString("rw-------");
      Files.createFile(temporary, PosixFilePermissions.asFileAttribute(permissions));
    } else {
      Files.createFile(temporary);
    }
    replace(destination, temporary, writer);
  }

  /** 既存のディレクトリ内に、書き手を区別できる一時ファイルを作る。 */
  public static Path createTemporary(Path target) throws IOException {
    String prefix = "." + target.getFileName() + ".p" + ProcessHandle.current().pid() + ".";
    return Files.createTempFile(target.toAbsolutePath().getParent(), prefix, ".tmp");
  }

  /** 同じ機械で書き手が終了した一時ファイルのうち、確定先の名前が対象に入るものだけ消す。 */
  public static void discardAbandoned(Path directory, Predicate<String> targets)
      throws IOException {
    try (var paths = Files.list(directory)) {
      for (Path path : (Iterable<Path>) paths::iterator) {
        var name = TEMPORARY.matcher(path.getFileName().toString());
        if (!name.matches() || !targets.test(name.group(1))) continue;
        long pid = Long.parseLong(name.group(2));
        if (ProcessHandle.of(pid).isEmpty()
            && Files.isRegularFile(path, LinkOption.NOFOLLOW_LINKS)) {
          Files.deleteIfExists(path);
        }
      }
    }
  }

  private static void replace(Path destination, Path temporary, Writer writer) throws IOException {
    try {
      try (OutputStream stream = Files.newOutputStream(temporary)) {
        writer.write(stream);
      }
      syncFile(temporary);
      Files.move(
          temporary,
          destination,
          StandardCopyOption.ATOMIC_MOVE,
          StandardCopyOption.REPLACE_EXISTING);
      syncDirectory(destination.getParent());
    } finally {
      Files.deleteIfExists(temporary);
    }
  }

  /** ディレクトリを作る。新しく作ったディレクトリごとに、その親のディレクトリを fsync する。 */
  public static void createDirectories(Path directory) throws IOException {
    Path absolute = directory.toAbsolutePath().normalize();
    if (Files.isDirectory(absolute)) {
      return;
    }
    Path existing = absolute;
    while (existing != null && !Files.exists(existing)) {
      existing = existing.getParent();
    }
    Files.createDirectories(absolute);
    for (Path created = absolute;
        created != null && !created.equals(existing);
        created = created.getParent()) {
      syncDirectory(created.getParent());
    }
  }

  /** ディレクトリを fsync し、その中での作成・rename・削除をディスクに書き出す。POSIX でないファイルシステムでは何もしない。 */
  public static void syncDirectory(Path directory) throws IOException {
    if (!POSIX) {
      return;
    }
    try (FileChannel channel = FileChannel.open(directory, StandardOpenOption.READ)) {
      channel.force(true);
    }
  }

  public static void syncFile(Path file) throws IOException {
    try (FileChannel channel = FileChannel.open(file, StandardOpenOption.WRITE)) {
      channel.force(true);
    }
  }
}
