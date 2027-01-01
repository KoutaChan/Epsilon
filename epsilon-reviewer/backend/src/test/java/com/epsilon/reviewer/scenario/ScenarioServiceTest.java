package com.epsilon.reviewer.scenario;

import com.epsilon.agent.policy.ModelFamilies;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.mahjong.rules.RewardUnit;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.reviewer.FixtureFamily;
import com.epsilon.reviewer.Gate;
import com.epsilon.reviewer.TestRecords;
import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.document.ModelInfo;
import com.epsilon.reviewer.document.ReadDocument;
import com.epsilon.reviewer.document.ResultMeta;
import com.epsilon.reviewer.document.ResultWriter;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.id.ResultId;
import com.epsilon.reviewer.model.ModelCatalog;
import com.epsilon.reviewer.model.ModelRegistry;
import com.epsilon.reviewer.record.LoadedRecord;
import com.epsilon.reviewer.store.ResultDraft;
import com.epsilon.reviewer.store.ResultStore;
import com.epsilon.reviewer.store.StoredResult;
import java.io.IOException;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ExecutorCompletionService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import org.testng.Assert;
import org.testng.annotations.AfterMethod;
import org.testng.annotations.BeforeMethod;
import org.testng.annotations.Test;

public class ScenarioServiceTest {
  private static final byte[] SOURCE = TestRecords.played(Variant.TENHOU_4P, 0);
  private static final ScenarioQuery QUERY =
      Position.of(LoadedRecord.read(SOURCE), 0, 0).query("{}", null);

  /** カタログのモデルが学んだ報酬。 */
  private static final RankReward REWARD =
      new RankReward(RewardUnit.TENHOU_PT, 135, List.of(90.0, 45.0, 0.0, -135.0));

  private TestReviewer reviewer;
  private ModelRegistry models;
  private ResultStore store;
  private ScenarioService service;

  @BeforeMethod
  public void create() throws IOException {
    reviewer = new TestReviewer();
    reviewer.family.rewards.put("checkpoint", REWARD);
    models =
        new ModelRegistry(
            ModelCatalog.load(reviewer.models, ModelFamilies.of(List.of(reviewer.family))), 1);
    store = ResultStore.open(reviewer.folder.path().resolve("results"));
    service = new ScenarioService(models);
  }

  @AfterMethod(alwaysRun = true)
  public void close() {
    store.close();
    models.close();
    reviewer.close();
  }

  /**
   * 解析したバージョンのモデルが無くなっていれば、同じモデルの今のバージョンで評価し、その温度を伝える。報酬を書いていない文書でも同じ。
   */
  @Test
  public void anotherVersionOfTheModelAnswers() throws IOException {
    ScenarioAnswer answer = service.answer(stored("four", "r1", REWARD, SOURCE), QUERY);
    for (RankReward analysed : Arrays.asList(REWARD, null))
      Assert.assertEquals(service.answer(stored("four", "r0", analysed, SOURCE), QUERY), answer);
    Assert.assertEquals(answer.temperature(), FixtureFamily.TEMPERATURE);
    StoredResult gone = stored("five", "r1", REWARD, SOURCE);
    TestReviewer.refused(ErrorCode.MODEL_UNAVAILABLE, () -> service.answer(gone, QUERY));
  }

  /** 画面は、もしもの損失を、文書に書いた報酬の単位に直して出す。 */
  @Test
  public void aVersionThatLearnedAnotherRewardDoesNotAnswer() throws IOException {
    var analysed = new RankReward(RewardUnit.POINTS, 48, List.of(45.0, 5.0, -15.0, -35.0));
    StoredResult result = stored("four", "r0", analysed, SOURCE);
    TestReviewer.refused(ErrorCode.MODEL_UNAVAILABLE, () -> service.answer(result, QUERY));
  }

  @Test
  public void anUnreadableRecordIsRefused() throws IOException {
    StoredResult broken = stored("four", "r1", REWARD, new byte[] {1, 2, 3});
    ReviewerException refused =
        TestReviewer.refused(ErrorCode.INVALID_RECORD, () -> service.answer(broken, QUERY));
    Assert.assertTrue(
        refused.getMessage().startsWith("The stored record can no longer be read: "),
        refused.getMessage());
  }

  /** 1 件を評価している間は 4 件まで待たせ、それより多ければすぐに断る。 */
  @Test
  public void tooManyRequestsAreRefusedAtOnce() throws Exception {
    StoredResult result = stored("four", "r1", REWARD, SOURCE);
    var evaluating = new Gate();
    reviewer.family.evaluating = evaluating;
    try (var threads = Executors.newVirtualThreadPerTaskExecutor()) {
      var answers = new ExecutorCompletionService<ScenarioAnswer>(threads);
      for (int i = 0; i < 6; i++) answers.submit(() -> service.answer(result, QUERY));
      Future<ScenarioAnswer> first = answers.take();
      evaluating.open();
      Assert.assertEquals(first.state(), Future.State.FAILED);
      Assert.assertEquals(((ReviewerException) first.exceptionNow()).code(), ErrorCode.BUSY);
      for (int i = 1; i < 6; i++) answers.take().get();
    }
  }

  /**
   * 解析結果を保存する。文書は、モデルの情報のある先頭だけを書く。
   *
   * @param reward 解析したモデルが学んだ報酬。文書に書かないなら null
   */
  private StoredResult stored(String modelId, String revision, RankReward reward, byte[] record)
      throws IOException {
    ResultId id = ResultId.random();
    ResultMeta meta =
        new ResultMeta(
            ResultWriter.FORMAT,
            id.value(),
            TestReviewer.OWNER.value(),
            ReadDocument.META.createdAt(),
            new ModelInfo(modelId, revision, "Model", "1"),
            ReadDocument.META.record());
    try (ResultDraft draft = store.draft(id)) {
      new ResultWriter(draft.document(), meta, reward, null).close();
      draft.commit(meta, record);
    }
    return store.find(TestReviewer.OWNER, id);
  }
}
