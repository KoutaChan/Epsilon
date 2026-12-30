package com.epsilon.reviewer.store;

import com.epsilon.reviewer.document.ResultMeta;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.id.OwnerId;
import com.epsilon.reviewer.id.ResultId;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.locks.Lock;
import java.util.concurrent.locks.ReadWriteLock;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/** 解析結果を保存する。見出しは起動時に全て読んで、メモリに持つ。読んでいる途中の結果を、削除が動かさないようにする。 */
public final class ResultStore implements AutoCloseable {
  private static final Logger LOG = LoggerFactory.getLogger(ResultStore.class);

  /** 解析した時刻の新しい順。同じ時刻なら id の順。 */
  private static final Comparator<ResultMeta> NEWEST_FIRST =
      Comparator.comparing((ResultMeta meta) -> Instant.parse(meta.createdAt()))
          .reversed()
          .thenComparing(ResultMeta::resultId);

  private final DataDirectory directory;
  private final Map<String, IndexEntry> index = new HashMap<>();

  /** index と、results の下のファイルを守る。 */
  private final ReadWriteLock guard = new ReentrantReadWriteLock();

  private ResultStore(DataDirectory directory) {
    this.directory = directory;
  }

  /**
   * 保存先を開く。誰の結果か分からないフォルダーは、警告のログを書いて飛ばす。
   *
   * @throws ReviewerException data_locked
   */
  public static ResultStore open(Path path) throws IOException {
    DataDirectory directory = DataDirectory.open(path);
    try {
      var store = new ResultStore(directory);
      for (Path folder : directory.stored()) store.load(folder);
      return store;
    } catch (IOException | RuntimeException failure) {
      directory.close();
      throw failure;
    }
  }

  private void load(Path folder) {
    String id = folder.getFileName().toString();
    try {
      IndexEntry entry = IndexEntry.read(folder);
      if (entry.problem() != null) LOG.warn("Cannot show the result {}: {}", id, entry.problem());
      index.put(id, entry);
    } catch (IOException | RuntimeException failure) {
      LOG.warn("Skipped the stored result {}: {}", id, failure.toString());
    }
  }

  /** オーナーの結果を、新しい順に返す。 */
  public List<ResultMeta> history(OwnerId owner) {
    return locked(
        guard.readLock(),
        () ->
            index.values().stream()
                .filter(entry -> entry.meta() != null && entry.owner().equals(owner.value()))
                .map(IndexEntry::meta)
                .sorted(NEWEST_FIRST)
                .toList());
  }

  /** @throws ReviewerException result_not_found（結果が無いか、オーナーが違う）・invalid_result（形が合わない） */
  public StoredResult find(OwnerId owner, ResultId id) {
    IndexEntry entry = locked(guard.readLock(), () -> index.get(id.value()));
    if (entry == null || !entry.owner().equals(owner.value()))
      throw new ReviewerException(ErrorCode.RESULT_NOT_FOUND);
    return open(entry, ErrorCode.RESULT_NOT_FOUND);
  }

  /** @throws ReviewerException share_not_found（結果が無い）・invalid_result（形が合わない） */
  public StoredResult shared(ResultId id) {
    IndexEntry entry = locked(guard.readLock(), () -> index.get(id.value()));
    if (entry == null) throw new ReviewerException(ErrorCode.SHARE_NOT_FOUND);
    return open(entry, ErrorCode.SHARE_NOT_FOUND);
  }

  private StoredResult open(IndexEntry entry, ErrorCode missing) {
    if (entry.problem() != null)
      throw new ReviewerException(ErrorCode.INVALID_RESULT, entry.problem());
    return new StoredResult(this, entry.meta(), missing);
  }

  /** 新しい結果を書き始める。 */
  public ResultDraft draft(ResultId id) throws IOException {
    return new ResultDraft(this, directory.stage(id));
  }

  /**
   * 結果を消す。履歴からも共有からも、すぐに見えなくなる。
   *
   * @throws ReviewerException {@link #find} が投げるもの
   */
  public void delete(OwnerId owner, ResultId id) {
    find(owner, id);
    Path removed =
        locked(
            guard.writeLock(),
            () -> {
              if (!index.containsKey(id.value()))
                throw new ReviewerException(ErrorCode.RESULT_NOT_FOUND);
              Path moved = directory.retire(id.value());
              index.remove(id.value());
              return moved;
            });
    DataDirectory.discard(removed);
  }

  /** 消しきれずに残った結果を消す。 */
  public void sweep() {
    directory.emptyTrash();
  }

  @Override
  public void close() {
    try {
      directory.close();
    } catch (IOException failure) {
      LOG.error("Could not release the data directory.", failure);
    }
  }

  void publish(Path folder, ResultMeta meta) {
    locked(
        guard.writeLock(),
        () -> {
          directory.publish(folder);
          return index.put(meta.resultId(), IndexEntry.of(meta));
        });
  }

  byte[] read(ResultMeta meta, String file, ErrorCode missing) {
    return locked(
        guard.readLock(),
        () -> {
          if (!index.containsKey(meta.resultId())) throw new ReviewerException(missing);
          return Files.readAllBytes(directory.stored(meta.resultId()).resolve(file));
        });
  }

  private static <T> T locked(Lock lock, FileTask<T> task) {
    lock.lock();
    try {
      return task.run();
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    } finally {
      lock.unlock();
    }
  }

  @FunctionalInterface
  private interface FileTask<T> {
    T run() throws IOException;
  }
}
