package com.epsilon.reviewer.store;

import com.epsilon.reviewer.id.ResultId;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.UUID;
import java.util.zip.GZIPInputStream;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * 保存先のフォルダーの配置と、ファイルの操作。保存した 1 件は results/&lt;resultId&gt;/ に、書いている途中の 1 件は
 * staging/&lt;resultId&gt;/ に、消した 1 件は trash/&lt;ランダムな UUID&gt;/ に置く。保存先はユーザーが選んだフォルダーのこともあるので、
 * どのフォルダーでも、名前が UUID でないものは読まず、消さない。
 */
final class ResultFiles {
  private static final Logger LOG = LoggerFactory.getLogger(ResultFiles.class);

  /** 保存で 1 件のフォルダーに書くファイル。消すときもこれだけを消す。 */
  private static final List<StoreLayout> ENTRY_FILES =
      List.of(StoreLayout.DOCUMENT, StoreLayout.RECORD, StoreLayout.META);

  /** ディレクトリを同期するのは Linux だけ（Windows ではディレクトリを開けない）。 */
  private static final boolean SYNC_DIRECTORIES =
      System.getProperty("os.name", "").toLowerCase(Locale.ROOT).contains("linux");

  private final Path results;
  private final Path staging;
  private final Path trash;

  ResultFiles(Path directory) {
    results = directory.resolve(StoreLayout.RESULTS.fileName());
    staging = directory.resolve(StoreLayout.STAGING.fileName());
    trash = directory.resolve(StoreLayout.TRASH.fileName());
  }

  /** results・staging・trash のフォルダーを作り、staging と trash に残っている結果を消す。 */
  void prepare() throws IOException {
    for (Path path : List.of(results, staging, trash)) Files.createDirectories(path);
    discardEntries(staging);
    discardEntries(trash);
  }

  /** results にあるもののうち、名前が結果の id の形のものの名前。 */
  List<String> stored() throws IOException {
    List<String> names = new ArrayList<>();
    try (DirectoryStream<Path> entries = Files.newDirectoryStream(results)) {
      for (Path entry : entries) {
        String name = entry.getFileName().toString();
        if (ResultId.isValid(name)) names.add(name);
      }
    }
    return names;
  }

  /** 保存した 1 件のファイルのパス。 */
  Path file(String resultId, StoreLayout file) {
    return results.resolve(resultId).resolve(file.fileName());
  }

  /** 書いている途中の 1 件のフォルダーを作る。 */
  Path stage(ResultId id) throws IOException {
    return Files.createDirectory(staging.resolve(id.value()));
  }

  /** 書き終えた 1 件のフォルダーを、results へアトミックに移す。 */
  void publish(Path staged, String resultId) throws IOException {
    Files.move(staged, results.resolve(resultId), StandardCopyOption.ATOMIC_MOVE);
  }

  /** results のフォルダーの中身の一覧を、ディスクに同期する。 */
  void syncResults() throws IOException {
    if (!SYNC_DIRECTORIES) return;
    try (FileChannel channel = FileChannel.open(results, StandardOpenOption.READ)) {
      channel.force(true);
    }
  }

  /**
   * 保存した 1 件のフォルダーを、trash へアトミックに移す。
   *
   * @return 移した先。中身は {@link #discard} で消す
   */
  Path retire(String resultId) throws IOException {
    Path removed = trash.resolve(UUID.randomUUID().toString());
    Files.move(results.resolve(resultId), removed, StandardCopyOption.ATOMIC_MOVE);
    return removed;
  }

  /** trash に残った、消しきれなかった結果を消す。 */
  void emptyTrash() {
    discardEntries(trash);
  }

  /** 新しいファイルを作って書き、ディスクに同期する。 */
  static void write(Path path, byte[] bytes) throws IOException {
    try (FileChannel channel =
        FileChannel.open(path, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
      var buffer = ByteBuffer.wrap(bytes);
      while (buffer.hasRemaining()) channel.write(buffer);
      channel.force(true);
    }
  }

  /** gzip のファイルを、展開したバイト列で読む。 */
  static byte[] gunzip(Path file) throws IOException {
    try (var in = new GZIPInputStream(Files.newInputStream(file))) {
      return in.readAllBytes();
    }
  }

  /**
   * 1 件のフォルダーから保存で書いたファイルを消し、空になったフォルダーも消す。保存で書いていないファイルは消さないので、それが残っていれば
   * フォルダーも残る。消せなくても警告のログを書くだけで、例外は投げない。
   */
  static void discard(Path entry) {
    try {
      for (StoreLayout file : ENTRY_FILES) Files.deleteIfExists(entry.resolve(file.fileName()));
      Files.deleteIfExists(entry);
    } catch (IOException failure) {
      LOG.warn("Could not delete {}: {}", entry, failure.toString());
    }
  }

  /** staging か trash に残った結果（名前が UUID で、リンクでないフォルダー）を消す。 */
  private static void discardEntries(Path directory) {
    try (DirectoryStream<Path> entries =
        Files.newDirectoryStream(
            directory,
            entry ->
                ResultId.isValid(entry.getFileName().toString())
                    && Files.isDirectory(entry, LinkOption.NOFOLLOW_LINKS))) {
      for (Path entry : entries) discard(entry);
    } catch (IOException failure) {
      LOG.warn("Could not list {}: {}", directory, failure.toString());
    }
  }
}
