package com.epsilon.reviewer.analysis;

import com.epsilon.reviewer.document.ResultMeta;
import com.epsilon.reviewer.document.ResultWriter;
import com.epsilon.reviewer.error.ErrorBody;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.id.JobId;
import com.epsilon.reviewer.id.OwnerId;
import com.epsilon.reviewer.id.RecordId;
import com.epsilon.reviewer.id.ResultId;
import com.epsilon.reviewer.model.ModelKey;
import com.epsilon.reviewer.model.ModelLease;
import com.epsilon.reviewer.model.ModelRegistry;
import com.epsilon.reviewer.record.PreparedRecord;
import com.epsilon.reviewer.record.PreparedRecords;
import com.epsilon.reviewer.store.ResultDraft;
import com.epsilon.reviewer.store.ResultStore;
import java.io.IOException;
import java.time.Duration;
import java.time.Instant;
import java.time.temporal.ChronoUnit;
import java.util.Map;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * 解析ジョブを、決まった数まで同時に実行し、残りは順に待たせる。終わっていないジョブはオーナーごとに 1 つまで。預けてある牌譜を受け取り、文書を
 * ストリームで書いて、元の牌譜と一緒に保存する。
 */
public final class AnalysisJobs implements AutoCloseable {
  private static final Logger LOG = LoggerFactory.getLogger(AnalysisJobs.class);

  private final PreparedRecords records;
  private final ModelRegistry models;
  private final ResultStore store;
  private final Duration retention;
  private final Map<JobId, Job> jobs = new ConcurrentHashMap<>();
  private final ThreadPoolExecutor workers;

  /** 判断を評価するスレッド。進んでいる全ての解析で分け合い、頼まれた順に評価するので、先に始まった解析から終わる。 */
  private final ExecutorService evaluators;

  /** 順番を待つか、実行中の仕事。 */
  private record Task(Job job, Runnable work) implements Runnable {
    @Override
    public void run() {
      work.run();
    }
  }

  public AnalysisJobs(
      PreparedRecords records, ModelRegistry models, ResultStore store, AnalysisSettings settings) {
    this.records = records;
    this.models = models;
    this.store = store;
    retention = Duration.ofHours(settings.keepHours());
    workers =
        new ThreadPoolExecutor(
            settings.workers(),
            settings.workers(),
            0,
            TimeUnit.SECONDS,
            new ArrayBlockingQueue<>(settings.queue()),
            Thread.ofPlatform().name("reviewer-analysis-", 1).factory());
    evaluators =
        Executors.newFixedThreadPool(
            settings.evaluationThreads(),
            Thread.ofPlatform().name("reviewer-evaluation-", 1).factory());
  }

  /**
   * 預けてある牌譜の解析を始める。受け付けられなければ、牌譜は預けたままにする。
   *
   * @throws ReviewerException record_expired・model_unavailable・analysis_active・queue_full・shutting_down
   */
  public synchronized JobSnapshot submit(OwnerId owner, RecordId recordId, ModelKey model) {
    PreparedRecord record = records.take(owner, recordId);
    var job = new Job(owner);
    try {
      models.catalog().require(model);
      if (jobs.values().stream().anyMatch(other -> other.owner.equals(owner) && !other.finished()))
        throw new ReviewerException(ErrorCode.ANALYSIS_ACTIVE);
      workers.execute(new Task(job, () -> run(job, record, model)));
    } catch (RejectedExecutionException full) {
      records.restore(record);
      throw new ReviewerException(
          workers.isShutdown() ? ErrorCode.SHUTTING_DOWN : ErrorCode.QUEUE_FULL);
    } catch (ReviewerException refused) {
      records.restore(record);
      throw refused;
    }
    jobs.put(job.id, job);
    return job.snapshot();
  }

  /** @throws ReviewerException job_not_found（知らないジョブか、ほかのオーナーのジョブ） */
  public JobSnapshot snapshot(OwnerId owner, JobId id) {
    return owned(owner, id).snapshot();
  }

  /**
   * ジョブを取り消す。順番を待っているジョブは、すぐに終わる。
   *
   * @throws ReviewerException job_not_found（知らないジョブか、ほかのオーナーのジョブ）
   */
  public JobSnapshot cancel(OwnerId owner, JobId id) {
    Job job = owned(owner, id);
    job.requestCancel();
    for (Runnable waiting : workers.getQueue())
      if (waiting instanceof Task task && task.job == job && workers.remove(task)) task.run();
    return job.snapshot();
  }

  /** 終わってから設定の時間を過ぎたジョブを忘れる。 */
  public void sweep() {
    Instant limit = Instant.now().minus(retention);
    jobs.values().removeIf(job -> job.finishedBefore(limit));
  }

  /** 全てのジョブを取り消し、実行中のジョブが止まるのを待つ。 */
  @Override
  public void close() {
    synchronized (this) {
      workers.shutdown();
      jobs.values().forEach(Job::requestCancel);
    }
    workers.close();
    evaluators.close();
  }

  private Job owned(OwnerId owner, JobId id) {
    Job job = jobs.get(id);
    if (job == null || !job.owner.equals(owner))
      throw new ReviewerException(ErrorCode.JOB_NOT_FOUND);
    return job;
  }

  private void run(Job job, PreparedRecord record, ModelKey model) {
    try {
      job.enter(JobStatus.RUNNING);
      job.complete(analyze(job, record, model));
    } catch (CancellationException cancelled) {
      job.cancelled();
    } catch (ReviewerException failure) {
      LOG.warn("Analysis job {} failed: {}", job.id.value(), failure.getMessage());
      job.fail(ErrorBody.of(failure));
    } catch (Exception | Error failure) {
      LOG.error("Analysis job {} failed.", job.id.value(), failure);
      job.fail(ErrorBody.of(ErrorCode.ANALYSIS_FAILED));
    } finally {
      records.release(record);
    }
  }

  private ResultId analyze(Job job, PreparedRecord prepared, ModelKey key) throws IOException {
    ResultId id = ResultId.random();
    try (ModelLease model = models.acquire(key);
        ResultDraft draft = store.draft(id)) {
      var meta =
          new ResultMeta(
              ResultWriter.FORMAT,
              id.value(),
              job.owner.value(),
              Instant.now().truncatedTo(ChronoUnit.MILLIS).toString(),
              model.info(),
              prepared.record().summary());
      try (var writer =
          new ResultWriter(draft.document(), meta, model.reward(), model.temperature())) {
        Analysis.run(prepared.record(), model, evaluators, job, writer);
      }
      job.enter(JobStatus.SAVING);
      draft.commit(meta, prepared.source());
    }
    return id;
  }
}
