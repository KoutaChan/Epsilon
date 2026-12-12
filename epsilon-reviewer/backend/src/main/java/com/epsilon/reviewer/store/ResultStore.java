package com.epsilon.reviewer.store;

import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.id.OwnerId;
import com.epsilon.reviewer.id.ResultId;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * 解析結果を保存する。1 件ごとに results/&lt;resultId&gt;/ に文書・牌譜・meta.json を置く。インデックスはメモリに持ち、起動時に
 * 各結果の meta.json を 1 回ずつ読んで作り、保存と削除のたびに更新する。インデックスの読み書きと、ファイルの読み込み・削除・確定は、
 * 1 つの読み書きのロックで分ける。
 */
public final class ResultStore implements AutoCloseable {
  private static final Logger LOG = LoggerFactory.getLogger(ResultStore.class);

  private final DataDirectoryLock lock;
  private final ResultFiles files;
  private final ResultIndex index = new ResultIndex();

  /** インデックスと、results の下のファイルを守るロック。 */
  private final ReentrantReadWriteLock guard = new ReentrantReadWriteLock();

  private ResultStore(DataDirectoryLock lock, ResultFiles files) {
    this.lock = lock;
    this.files = files;
  }

  /**
   * 保存先を開く。ロックを取り、staging と trash に残っている結果を消してから、インデックスを作る。読めない結果や形の違う結果は、
   * 警告のログを 1 行書いて飛ばす。
   *
   * @throws ReviewerException data_locked
   */
  public static ResultStore open(Path directory) throws IOException {
    Files.createDirectories(directory);
    DataDirectoryLock lock = DataDirectoryLock.acquire(directory);
    try {
      var store = new ResultStore(lock, new ResultFiles(directory));
      store.files.prepare();
      store.load();
      return store;
    } catch (IOException | RuntimeException failure) {
      lock.close();
      throw failure;
    }
  }

  /** オーナーの結果を、createdAt の新しい順に返す。時刻が同じなら resultId の昇順に並べる。 */
  public List<ResultMeta> history(OwnerId owner) {
    guard.readLock().lock();
    try {
      return index.history(owner);
    } finally {
      guard.readLock().unlock();
    }
  }

  /** @throws ReviewerException result_not_found（結果が無い、またはオーナーが違う）、invalid_result（形式が合わず読めない） */
  public ResultMeta find(OwnerId owner, ResultId id) {
    guard.readLock().lock();
    try {
      return index.owned(owner, id);
    } finally {
      guard.readLock().unlock();
    }
  }

  /** @throws ReviewerException share_not_found（結果が無い）、invalid_result（形式が合わず読めない） */
  public ResultMeta findShared(ResultId id) {
    guard.readLock().lock();
    try {
      return index.shared(id);
    } finally {
      guard.readLock().unlock();
    }
  }

  /**
   * 保存した文書を、gzip のまま全て読む。
   *
   * @param removed 結果を見つけた後に消されていたときのエラーコード
   * @throws ReviewerException {@code removed}（結果を見つけた後に消された）
   * @throws UncheckedIOException 文書を読めない
   */
  public byte[] readDocument(ResultMeta meta, ErrorCode removed) {
    return read(meta, StoreLayout.DOCUMENT, removed, Files::readAllBytes);
  }

  /**
   * 元の牌譜を、展開したバイト列で読む。
   *
   * @throws ReviewerException result_not_found（結果を見つけた後に消された）
   * @throws UncheckedIOException 牌譜を読めない
   */
  public byte[] readRecord(ResultMeta meta) {
    return read(meta, StoreLayout.RECORD, ErrorCode.RESULT_NOT_FOUND, ResultFiles::gunzip);
  }

  /** 保存を始める。書いている途中のファイルは staging/&lt;id&gt;/ に置く。 */
  public ResultDraft draft(ResultId id) throws IOException {
    return new ResultDraft(files.stage(id));
  }

  /**
   * 1 件を確定する。文書を閉じ、meta.json を書いて同期してから、フォルダーを results/ へアトミックに移してインデックスに足す。文書と牌譜を
   * 書き終えていなければ IllegalStateException を投げる。meta.json が起動時にインデックスへ読める大きさを超えるなら、何も確定せずに
   * IOException を投げる。
   */
  public ResultMeta commit(ResultDraft draft, ResultMeta meta) throws IOException {
    Path directory = draft.seal();
    MetaFile.write(directory.resolve(StoreLayout.META.fileName()), meta);
    var entry = ResultIndex.Entry.of(meta);
    guard.writeLock().lock();
    try {
      files.publish(directory, meta.resultId());
      draft.committed();
      index.add(entry);
    } finally {
      guard.writeLock().unlock();
    }
    files.syncResults();
    return meta;
  }

  /**
   * 結果をインデックスから外し、trash へ移して消す。外した時点で履歴から見えなくなり、共有も止まる。消しきれなかったものは
   * {@link #sweep} が消す。結果が無いか、オーナーが違えば result_not_found で断る。
   *
   * @throws UncheckedIOException 結果を trash へ移せない
   */
  public void delete(OwnerId owner, ResultId id) {
    Path removed;
    guard.writeLock().lock();
    try {
      ResultMeta meta =
          index
              .get(id.value())
              .filter(found -> found.owner().equals(owner.value()))
              .orElseThrow(() -> new ReviewerException(ErrorCode.RESULT_NOT_FOUND));
      removed = files.retire(id.value());
      index.remove(meta);
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    } finally {
      guard.writeLock().unlock();
    }
    ResultFiles.discard(removed);
  }

  /**
   * デスクトップ版で、文書をファイルに書き出す。新しい一時ファイル（&lt;target&gt;.&lt;UUID&gt;.tmp）へコピーしてから
   * &lt;target&gt; と置き換える。書き換えるのは選ばれたファイルだけで、ほかの既にあるファイルには触れない。
   *
   * @param target 書き出すファイルの絶対パス。フォルダーは既にあること
   * @throws ReviewerException result_not_found・invalid_request
   * @throws UncheckedIOException 書き出せない（結果を見つけた後に消されたときも）
   */
  public void export(OwnerId owner, ResultId id, Path target) {
    ResultMeta meta = find(owner, id);
    Path folder = target.getParent();
    if (!target.isAbsolute() || folder == null || !Files.isDirectory(folder))
      throw new ReviewerException(
          ErrorCode.INVALID_REQUEST, "path must be an absolute file path in an existing folder.");
    Path temporary = target.resolveSibling(target.getFileName() + "." + UUID.randomUUID() + ".tmp");
    try {
      guard.readLock().lock();
      try {
        Files.copy(indexed(meta, StoreLayout.DOCUMENT), temporary);
      } finally {
        guard.readLock().unlock();
      }
      Files.move(
          temporary, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
    } catch (IOException failure) {
      try {
        Files.deleteIfExists(temporary);
      } catch (IOException cleanup) {
        failure.addSuppressed(cleanup);
      }
      throw new UncheckedIOException(failure);
    }
  }

  /** trash に残った、消しきれなかった結果を消す。 */
  public void sweep() {
    files.emptyTrash();
  }

  @Override
  public void close() {
    try {
      lock.close();
    } catch (IOException failure) {
      LOG.error("Could not release the data directory lock.", failure);
    }
  }

  /** results の各結果の meta.json を読んで、インデックスを作る。 */
  private void load() throws IOException {
    for (String name : files.stored())
      try {
        MetaFile file = MetaFile.read(files.file(name, StoreLayout.META), name);
        ResultMeta meta;
        try {
          meta = file.meta();
        } catch (IllegalArgumentException | ReviewerException invalid) {
          index.addUnreadable(name, file.owner(), invalid.getMessage());
          throw invalid;
        }
        index.add(ResultIndex.Entry.of(meta));
      } catch (IOException | RuntimeException failure) {
        LOG.warn("Skipped the stored result {}: {}", name, failure.toString());
      }
  }

  /** インデックスにある結果のファイルを、読み込みのロックの中で 1 つ読む。消されていれば {@code removed} で断る。 */
  private byte[] read(ResultMeta meta, StoreLayout file, ErrorCode removed, FileBytes reader) {
    guard.readLock().lock();
    try {
      return reader.read(indexed(meta, file));
    } catch (NoSuchFileException failure) {
      throw new ReviewerException(removed);
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    } finally {
      guard.readLock().unlock();
    }
  }

  /**
   * インデックスにある結果のファイルのパス。{@code guard} のロックを取った中で呼ぶ。
   *
   * @throws NoSuchFileException 結果がインデックスに無い（見つけた後に消された）
   */
  private Path indexed(ResultMeta meta, StoreLayout file) throws NoSuchFileException {
    if (index.get(meta.resultId()).isEmpty()) throw new NoSuchFileException(meta.resultId());
    return files.file(meta.resultId(), file);
  }

  /** ファイルの中身をバイト列で読む方法。 */
  @FunctionalInterface
  private interface FileBytes {
    byte[] read(Path file) throws IOException;
  }
}
