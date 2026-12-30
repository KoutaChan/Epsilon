package com.epsilon.reviewer.store;

import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.id.ResultId;
import java.io.Closeable;
import java.io.IOException;
import java.nio.channels.FileChannel;
import java.nio.channels.OverlappingFileLockException;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * 保存先のフォルダー。保存した 1 件は results/&lt;resultId&gt;/ に、書いている途中の 1 件は staging/&lt;resultId&gt;/ に、消した
 * 1 件は trash/&lt;UUID&gt;/ に置く。開いている間は reviewer.lock に OS のロックを取り、ほかのレビュアーに同じ保存先を使わせない。
 *
 * <p>ユーザーが選んだフォルダーのこともあるので、名前が UUID でないものは読まず、消さない。1 件のフォルダーからも、保存で書いたファイルだけを消す。
 */
final class DataDirectory implements Closeable {
  /** 解析結果の文書（gzip）。 */
  static final String DOCUMENT = "result.json.gz";

  /** 元の牌譜（gzip）。 */
  static final String RECORD = "record.gz";

  /** 結果の見出し。最後に書く。 */
  static final String META = "meta.json";

  private static final Logger LOG = LoggerFactory.getLogger(DataDirectory.class);

  /** フォルダーそのものを開いて同期できるのは Linux だけ。 */
  private static final boolean SYNC_DIRECTORIES =
      System.getProperty("os.name").equalsIgnoreCase("Linux");

  private final FileChannel lock;
  private final Path results;
  private final Path staging;
  private final Path trash;

  private DataDirectory(FileChannel lock, Path directory) throws IOException {
    this.lock = lock;
    results = Files.createDirectories(directory.resolve("results"));
    staging = Files.createDirectories(directory.resolve("staging"));
    trash = Files.createDirectories(directory.resolve("trash"));
  }

  /**
   * 保存先を開き、前に終わったときに残った staging と trash の中身を消す。
   *
   * @throws ReviewerException data_locked
   */
  static DataDirectory open(Path directory) throws IOException {
    Files.createDirectories(directory);
    FileChannel lock =
        FileChannel.open(
            directory.resolve("reviewer.lock"),
            StandardOpenOption.CREATE,
            StandardOpenOption.WRITE);
    try {
      if (!locked(lock)) throw new ReviewerException(ErrorCode.DATA_LOCKED);
      var opened = new DataDirectory(lock, directory);
      discardAll(opened.staging);
      discardAll(opened.trash);
      return opened;
    } catch (IOException | RuntimeException failure) {
      lock.close();
      throw failure;
    }
  }

  private static boolean locked(FileChannel channel) throws IOException {
    try {
      return channel.tryLock() != null;
    } catch (OverlappingFileLockException sameProcess) {
      return false;
    }
  }

  /** 保存した結果のフォルダー。 */
  List<Path> stored() throws IOException {
    return entries(results);
  }

  Path stored(String resultId) {
    return results.resolve(resultId);
  }

  /** 書いている途中の 1 件のフォルダーを作る。 */
  Path stage(ResultId id) throws IOException {
    return Files.createDirectory(staging.resolve(id.value()));
  }

  /** 書き終えた 1 件を results へアトミックに移す。移した後の同期に失敗しても、結果はもう読めるので、警告のログだけを書く。 */
  void publish(Path staged) throws IOException {
    Files.move(staged, results.resolve(staged.getFileName()), StandardCopyOption.ATOMIC_MOVE);
    if (!SYNC_DIRECTORIES) return;
    try (FileChannel channel = FileChannel.open(results, StandardOpenOption.READ)) {
      channel.force(true);
    } catch (IOException failure) {
      LOG.warn("Could not sync {}: {}", results, failure.toString());
    }
  }

  /**
   * 保存した 1 件を trash へアトミックに移す。
   *
   * @return 移した先。{@link #discard} で消す
   */
  Path retire(String resultId) throws IOException {
    return Files.move(
        stored(resultId),
        trash.resolve(UUID.randomUUID().toString()),
        StandardCopyOption.ATOMIC_MOVE);
  }

  /** 消しきれずに trash に残った結果を消す。 */
  void emptyTrash() {
    discardAll(trash);
  }

  /** 1 件のフォルダーから、保存で書いたファイルと、空になったフォルダーを消す。消せなければ、警告のログだけを書く。 */
  static void discard(Path entry) {
    try {
      for (String file : List.of(DOCUMENT, RECORD, META)) Files.deleteIfExists(entry.resolve(file));
      Files.deleteIfExists(entry);
    } catch (IOException failure) {
      LOG.warn("Could not delete {}: {}", entry, failure.toString());
    }
  }

  @Override
  public void close() throws IOException {
    lock.close();
  }

  private static void discardAll(Path directory) {
    try {
      entries(directory).forEach(DataDirectory::discard);
    } catch (IOException failure) {
      LOG.warn("Could not list {}: {}", directory, failure.toString());
    }
  }

  /** 名前が UUID で、リンクでないフォルダー。 */
  private static List<Path> entries(Path directory) throws IOException {
    List<Path> found = new ArrayList<>();
    try (DirectoryStream<Path> entries = Files.newDirectoryStream(directory)) {
      for (Path entry : entries)
        if (ResultId.isValid(entry.getFileName().toString())
            && Files.isDirectory(entry, LinkOption.NOFOLLOW_LINKS)) found.add(entry);
    }
    return found;
  }
}
