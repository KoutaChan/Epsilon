package com.epsilon.reviewer.scenario;

import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.id.ResultId;
import com.epsilon.reviewer.model.ModelKey;
import com.epsilon.reviewer.model.ModelLease;
import com.epsilon.reviewer.model.ModelRegistry;
import com.epsilon.reviewer.record.LoadedRecord;
import com.epsilon.reviewer.store.StoredResult;
import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.locks.ReentrantLock;

/**
 * 保存した解析の判断を、局面を変えて評価し直す（もしも）。評価は来た順に 1 件ずつ行い、待ちが増えすぎたら busy で断る。読んだ牌譜は、
 * 続けて使われる間は持っておく。
 */
public final class ScenarioService {
  /** 受け付ける件数の上限。評価中の 1 件を含む。 */
  private static final int ADMITTED = 5;

  /** 順番を待つ時間の上限。 */
  private static final Duration WAIT = Duration.ofSeconds(3);

  /** 使われない牌譜を外すまでの時間。 */
  private static final Duration IDLE = Duration.ofMinutes(10);

  private static final int KEPT_RECORDS = 8;

  private final ModelRegistry models;
  private final Semaphore admission = new Semaphore(ADMITTED);
  private final ReentrantLock turn = new ReentrantLock(true);

  /** 結果の id ごとの牌譜（使っていない順）。読み書きは、この表のロックで守る。 */
  private final Map<String, Kept> records = new LinkedHashMap<>(16, 0.75f, true);

  private record Kept(LoadedRecord record, long usedAt) {}

  public ScenarioService(ModelRegistry models) {
    this.models = models;
  }

  /**
   * @throws ReviewerException busy・model_unavailable・invalid_request・invalid_record・invalid_edit・
   *     decision_not_found と、牌譜を読むときの {@link StoredResult#record} の例外
   */
  public ScenarioAnswer answer(StoredResult result, ScenarioQuery query) {
    ModelKey model = models.catalog().successor(ModelKey.of(result.meta().model()));
    models.catalog().require(model);
    if (!admission.tryAcquire()) throw new ReviewerException(ErrorCode.BUSY);
    try {
      if (!turn.tryLock(WAIT.toMillis(), TimeUnit.MILLISECONDS))
        throw new ReviewerException(ErrorCode.BUSY);
      try {
        LocatedDecision decision = LocatedDecision.find(record(result), query);
        try (ModelLease lease = models.acquire(model)) {
          return Scenario.answer(decision, query.edits(), query.call(), lease);
        }
      } finally {
        turn.unlock();
      }
    } catch (InterruptedException interrupted) {
      Thread.currentThread().interrupt();
      throw new ReviewerException(ErrorCode.SHUTTING_DOWN);
    } finally {
      admission.release();
    }
  }

  /** 削除した結果の牌譜を外す。 */
  public void forget(ResultId id) {
    synchronized (records) {
      records.remove(id.value());
    }
  }

  /** しばらく使われていない牌譜を外す。 */
  public void sweep() {
    long now = System.nanoTime();
    synchronized (records) {
      records.values().removeIf(kept -> now - kept.usedAt > IDLE.toNanos());
    }
  }

  private LoadedRecord record(StoredResult result) {
    String id = result.meta().resultId();
    Kept kept;
    synchronized (records) {
      kept = records.get(id);
    }
    LoadedRecord record = kept == null ? read(result) : kept.record;
    synchronized (records) {
      records.put(id, new Kept(record, System.nanoTime()));
      if (records.size() > KEPT_RECORDS) records.remove(records.keySet().iterator().next());
    }
    return record;
  }

  private static LoadedRecord read(StoredResult result) {
    byte[] bytes = result.record();
    try {
      return LoadedRecord.read(bytes);
    } catch (IllegalArgumentException failure) {
      throw new ReviewerException(
          ErrorCode.INVALID_RECORD,
          "The stored record can no longer be read: " + failure.getMessage());
    }
  }
}
