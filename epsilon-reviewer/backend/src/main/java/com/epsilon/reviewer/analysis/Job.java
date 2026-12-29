package com.epsilon.reviewer.analysis;

import com.epsilon.reviewer.error.ErrorBody;
import com.epsilon.reviewer.id.JobId;
import com.epsilon.reviewer.id.OwnerId;
import com.epsilon.reviewer.id.ResultId;
import java.time.Instant;
import java.util.concurrent.CancellationException;

/** 1 つの解析ジョブの状態。終わった後もしばらく覚えておくので、牌譜とモデルは持たない。 */
final class Job implements Progress {
  final JobId id = JobId.random();
  final OwnerId owner;
  private JobStatus status = JobStatus.QUEUED;
  private boolean cancelRequested;
  private int progress;
  private ResultId result;
  private ErrorBody error;
  private Instant finishedAt;

  Job(OwnerId owner) {
    this.owner = owner;
  }

  synchronized JobSnapshot snapshot() {
    return new JobSnapshot(
        id.value(), status, progress, result == null ? null : result.value(), error);
  }

  synchronized boolean finished() {
    return status.finished();
  }

  synchronized boolean finishedBefore(Instant limit) {
    return finishedAt != null && finishedAt.isBefore(limit);
  }

  /** 取り消しを頼む。保存が始まった後は効かない。 */
  synchronized void requestCancel() {
    cancelRequested |= status.cancellable();
  }

  /** @throws CancellationException 取り消しを頼まれているか、スレッドが割り込まれた */
  @Override
  public synchronized void update(int percent) {
    if (cancelRequested || Thread.currentThread().isInterrupted())
      throw new CancellationException("Analysis was cancelled.");
    progress = percent;
  }

  /** @throws CancellationException 取り消しを頼まれている */
  synchronized void enter(JobStatus next) {
    update(progress);
    status = next;
  }

  synchronized void complete(ResultId result) {
    this.result = result;
    progress = 100;
    finish(JobStatus.COMPLETED);
  }

  synchronized void fail(ErrorBody error) {
    this.error = error;
    finish(JobStatus.FAILED);
  }

  synchronized void cancelled() {
    finish(JobStatus.CANCELLED);
  }

  private void finish(JobStatus finished) {
    status = finished;
    finishedAt = Instant.now();
  }
}
