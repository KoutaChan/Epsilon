package com.epsilon.reviewer.analysis;

import com.epsilon.agent.policy.ModelFamilies;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.reviewer.Gate;
import com.epsilon.reviewer.TestRecords;
import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.id.JobId;
import com.epsilon.reviewer.id.OwnerId;
import com.epsilon.reviewer.id.RecordId;
import com.epsilon.reviewer.id.ResultId;
import com.epsilon.reviewer.json.Json;
import com.epsilon.reviewer.model.ModelCatalog;
import com.epsilon.reviewer.model.ModelKey;
import com.epsilon.reviewer.model.ModelRegistry;
import com.epsilon.reviewer.record.LoadedRecord;
import com.epsilon.reviewer.record.PreparedRecords;
import com.epsilon.reviewer.store.ResultStore;
import com.epsilon.reviewer.store.StoredResult;
import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import org.testng.Assert;
import org.testng.annotations.AfterMethod;
import org.testng.annotations.BeforeMethod;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

public class AnalysisJobsTest {
  private static final OwnerId OWNER = TestReviewer.OWNER;
  private static final OwnerId OTHER = TestReviewer.OTHER;
  private static final byte[] SOURCE = TestRecords.played(Variant.TENHOU_4P, 0);
  private static final LoadedRecord RECORD = LoadedRecord.read(SOURCE);

  private PreparedRecords records;
  private TestReviewer reviewer;
  private ModelRegistry models;
  private ResultStore store;
  private AnalysisJobs jobs;

  @BeforeMethod
  public void create() throws IOException {
    reviewer = new TestReviewer();
    records = new PreparedRecords();
    models =
        new ModelRegistry(
            ModelCatalog.load(reviewer.models, ModelFamilies.of(List.of(reviewer.family))), 1);
    store = ResultStore.open(reviewer.folder.path().resolve("jobs"));
    jobs = jobs(1, 1);
  }

  private AnalysisJobs jobs(int workers, int evaluators) {
    return new AnalysisJobs(
        records, models, store, new AnalysisSettings(workers, evaluators, 1, 0));
  }

  @AfterMethod(alwaysRun = true)
  public void close() {
    jobs.close();
    store.close();
    models.close();
    reviewer.close();
  }

  @Test
  public void aFinishedJobNamesTheStoredResult() {
    JobId id = start(OWNER);
    JobSnapshot job = finished(OWNER, id);
    Assert.assertEquals(job.status(), JobStatus.COMPLETED);
    Assert.assertEquals(job.progress(), 100);
    StoredResult result = store.find(OWNER, new ResultId(job.resultId()));
    Assert.assertEquals(result.meta().record(), RECORD.summary());
    Assert.assertEquals(result.record(), TestRecords.gunzip(SOURCE));
    TestReviewer.refused(ErrorCode.JOB_NOT_FOUND, () -> jobs.snapshot(OTHER, id));
    jobs.sweep();
    TestReviewer.refused(ErrorCode.JOB_NOT_FOUND, () -> jobs.snapshot(OWNER, id));
  }

  /** 受け付けられなかった牌譜は、後でもう一度送れる。 */
  @Test
  public void aRefusedSubmissionKeepsTheRecord() {
    var evaluating = new Gate();
    reviewer.family.evaluating = evaluating;
    RecordId waiting = prepare(OWNER);
    TestReviewer.refused(
        ErrorCode.MODEL_UNAVAILABLE, () -> jobs.submit(OWNER, waiting, new ModelKey("five", "r1")));
    JobId running = start(OWNER);
    TestReviewer.refused(
        ErrorCode.ANALYSIS_ACTIVE, () -> jobs.submit(OWNER, waiting, TestReviewer.FOUR));
    evaluating.awaitArrival();
    JobId queued = start(OTHER);
    OwnerId third = OwnerId.fromCookieKey("third");
    RecordId crowded = prepare(third);
    TestReviewer.refused(
        ErrorCode.QUEUE_FULL, () -> jobs.submit(third, crowded, TestReviewer.FOUR));
    evaluating.open();
    finished(OWNER, running);
    finished(OTHER, queued);
    for (var kept : Map.of(OWNER, waiting, third, crowded).entrySet()) {
      OwnerId owner = kept.getKey();
      RecordId record = kept.getValue();
      finished(owner, new JobId(jobs.submit(owner, record, TestReviewer.FOUR).jobId()));
      TestReviewer.refused(
          ErrorCode.RECORD_EXPIRED, () -> jobs.submit(owner, record, TestReviewer.FOUR));
    }
  }

  /** 待っているジョブも、実行中のジョブも取り消せる。待っているジョブはすぐに終わる。何も保存しない。 */
  @Test
  public void cancelledJobsSaveNothing() {
    var evaluating = new Gate();
    reviewer.family.evaluating = evaluating;
    JobId running = start(OWNER);
    evaluating.awaitArrival();
    JobId queued = start(OTHER);
    TestReviewer.refused(ErrorCode.JOB_NOT_FOUND, () -> jobs.cancel(OTHER, running));
    Assert.assertEquals(jobs.cancel(OWNER, running).status(), JobStatus.RUNNING);
    Assert.assertEquals(jobs.cancel(OTHER, queued).status(), JobStatus.CANCELLED);
    evaluating.open();
    Assert.assertEquals(finished(OWNER, running).status(), JobStatus.CANCELLED);
    Assert.assertEquals(store.history(OWNER), List.of());
    Assert.assertEquals(reviewer.folder.names("jobs/staging"), List.of());
  }

  /** 先に始まった解析が評価を待つ間も、空いているスレッドで次の解析が進む。 */
  @Test
  public void runningJobsShareTheEvaluationThreads() {
    jobs.close();
    jobs = jobs(2, 2);
    var first = new Gate();
    var reached = new AtomicBoolean();
    reviewer.family.evaluating =
        () -> {
          if (reached.compareAndSet(false, true)) first.run();
        };
    JobId held = start(OWNER);
    first.awaitArrival();
    Assert.assertEquals(finished(OTHER, start(OTHER)).status(), JobStatus.COMPLETED);
    Assert.assertEquals(jobs.snapshot(OWNER, held).status(), JobStatus.RUNNING);
    first.open();
    Assert.assertEquals(finished(OWNER, held).status(), JobStatus.COMPLETED);
  }

  @DataProvider
  public Object[][] failures() {
    return new Object[][] {
      {new IllegalStateException("Broken."), ErrorCode.ANALYSIS_FAILED},
      {new ReviewerException(ErrorCode.MODEL_UNAVAILABLE), ErrorCode.MODEL_UNAVAILABLE}
    };
  }

  @Test(dataProvider = "failures")
  public void aFailedJobSaysWhy(RuntimeException failure, ErrorCode code) {
    reviewer.family.evaluating =
        () -> {
          throw failure;
        };
    JobSnapshot job = finished(OWNER, start(OWNER));
    Assert.assertEquals(job.status(), JobStatus.FAILED);
    Assert.assertEquals(job.error().code(), code.code());
    Assert.assertEquals(reviewer.folder.names("jobs/staging"), List.of());
  }

  @Test(timeOut = 30_000)
  public void closingCancelsTheJobs() {
    var evaluating = new Gate();
    reviewer.family.evaluating = evaluating;
    JobId running = start(OWNER);
    evaluating.awaitArrival();
    Thread closing = Thread.startVirtualThread(jobs::close);
    RecordId late = prepare(OTHER);
    while (closing.getState() != Thread.State.TIMED_WAITING) Thread.onSpinWait();
    TestReviewer.refused(
        ErrorCode.SHUTTING_DOWN, () -> jobs.submit(OTHER, late, TestReviewer.FOUR));
    evaluating.open();
    Assert.assertEquals(finished(OWNER, running).status(), JobStatus.CANCELLED);
  }

  private RecordId prepare(OwnerId owner) {
    return records.add(owner, RECORD, SOURCE).id();
  }

  private JobId start(OwnerId owner) {
    return new JobId(jobs.submit(owner, prepare(owner), TestReviewer.FOUR).jobId());
  }

  private JobSnapshot finished(OwnerId owner, JobId id) {
    TestReviewer.await(() -> TestReviewer.json(Json.write(jobs.snapshot(owner, id))));
    return jobs.snapshot(owner, id);
  }
}
