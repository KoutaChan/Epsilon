package com.epsilon.reviewer.analysis;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.policy.Evaluation;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.record.RecordEvent;
import com.epsilon.mahjong.record.RecordedRound;
import com.epsilon.mahjong.record.SceneGames;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.reviewer.TestRecords;
import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.document.ReadDocument;
import com.epsilon.reviewer.document.TableJson;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.record.LoadedRecord;
import com.epsilon.reviewer.review.InputRecorder;
import com.epsilon.reviewer.review.ReviewModel;
import com.epsilon.reviewer.view.RecordTable;
import com.epsilon.reviewer.view.Step;
import com.google.gson.stream.JsonWriter;
import java.io.IOException;
import java.io.StringWriter;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.Queue;
import java.util.concurrent.CancellationException;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Function;
import java.util.stream.IntStream;
import org.testng.Assert;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** 牌譜から解析結果の文書を作るまで。局面はイベントを当てた卓と、選んだ手は次に起きたことと、点は牌譜と突き合わせる。 */
public class AnalysisTest {
  /** 選んだ手が起こす手順。見送りは何も起こさない。 */
  private static final Map<Action.Type, String> EVENTS =
      Map.of(
          Action.Type.DAHAI, "dahai",
          Action.Type.RIICHI_DAHAI, "reach",
          Action.Type.CHI, "chi",
          Action.Type.PON, "pon",
          Action.Type.DAIMINKAN, "daiminkan",
          Action.Type.ANKAN, "ankan",
          Action.Type.KAKAN, "kakan",
          Action.Type.TSUMO_AGARI, "hora",
          Action.Type.RON_AGARI, "hora",
          Action.Type.NUKI, "kita");

  @DataProvider
  public Object[][] records() {
    return new Object[][] {
      {TestRecords.load(Variant.TENHOU_4P, 0)},
      {TestRecords.load(Variant.TENHOU_4P, 1)},
      {TestRecords.load(Variant.TENHOU_3P, 0)},
      {TestRecords.load(Variant.TENHOU_3P, 1)},
      {LoadedRecord.read(TestRecords.tenhou(SceneGames.paoTsumo()))}
    };
  }

  @Test(dataProvider = "records")
  public void everyStepRestoresTheTableAfterItsEvent(LoadedRecord record) throws IOException {
    ReadDocument document = ReadDocument.analyze(record, new InputRecorder(record.variant()));
    List<ReadDocument.Step> steps =
        document.steps().stream().filter(step -> !step.decision()).toList();
    Assert.assertEquals(steps.size(), record.stepCount());
    for (int position = 0; position < steps.size(); position++)
      Assert.assertEquals(steps.get(position).position(), position);
    for (int index = 0; index < record.rounds().size(); index++) {
      RecordedRound round = record.rounds().get(index);
      var table = new RecordTable(round);
      int position = record.firstStep(index);
      assertTable(steps.get(position++), "start_kyoku", table);
      for (RecordEvent event : round.events()) {
        if (Step.declaresRiichi(event)) assertTable(steps.get(position++), "reach", table);
        table.apply(event);
        assertTable(steps.get(position++), Step.of(event).kind().wireName(), table);
      }
      ReadDocument.Step last = steps.get(position + Math.max(1, round.result().wins().size()));
      Assert.assertEquals(last.event(), "end_kyoku");
      Assert.assertEquals(scores(last), scoresAfter(record, index));
    }
    Assert.assertEquals(steps.getLast().event(), "end_game");
  }

  @Test(dataProvider = "records")
  public void theChosenCandidateIsWhatHappensNext(LoadedRecord record) throws IOException {
    ReadDocument document = ReadDocument.analyze(record, new InputRecorder(record.variant()));
    int chosen = 0;
    for (int index = 0; index < document.steps().size(); index++) {
      ReadDocument.Step decision = document.steps().get(index);
      if (!decision.decision() || decision.chosen() < 0) continue;
      Action action = decision.actions().get(decision.chosen());
      if (action.type() == Action.Type.PASS) continue;
      String expected = EVENTS.getOrDefault(action.type(), "ryukyoku");
      Assert.assertTrue(
          document.steps().stream()
              .skip(index)
              .dropWhile(ReadDocument.Step::decision)
              .takeWhile(step -> !step.decision())
              .anyMatch(
                  step ->
                      step.event().equals(expected)
                          && (expected.equals("ryukyoku")
                              || step.json().get("actor").getAsInt() == decision.seat())),
          decision.json() + " at " + decision.position());
      chosen++;
    }
    Assert.assertTrue(chosen > 0);
  }

  /** 価値は番号 2 つごとに同じで、モデルは最後の合法手を選ぶ。 */
  @Test
  public void candidatesAreOrderedByLossThenTheGreedyMoveThenTheLegalOrder() throws IOException {
    List<List<Integer>> legal = new ArrayList<>();
    ReadDocument document =
        ReadDocument.analyze(
            TestRecords.load(Variant.TENHOU_4P, 0),
            model(
                true,
                codes -> {
                  legal.add(Arrays.stream(codes).boxed().toList());
                  float[] values = new float[codes.length];
                  for (int i = 0; i < codes.length; i++) values[i] = codes[i] / 2 * -0.25f;
                  return new Evaluation(uniform(codes.length), values, codes.length - 1);
                }));
    Assert.assertEquals(document.json().get("temperature").getAsDouble(), 0.5);
    for (int index = 0; index < legal.size(); index++) {
      int greedy = legal.get(index).getLast();
      List<Integer> expected =
          legal.get(index).stream()
              .sorted(
                  Comparator.<Integer>comparingInt(code -> code / 2)
                      .thenComparing(code -> code != greedy))
              .toList();
      ReadDocument.Step step = document.decisions().get(index);
      Assert.assertEquals(step.actions().stream().map(Action::code).toList(), expected);
      Assert.assertEquals(
          step.values(),
          expected.stream().map(code -> (code / 2 - expected.getFirst() / 2) * 0.25f).toList());
    }
  }

  @Test
  public void aModelWithoutValuesIsOrderedByProbability() throws IOException {
    ReadDocument document =
        ReadDocument.analyze(
            TestRecords.load(Variant.TENHOU_4P, 0),
            model(
                false,
                codes -> {
                  float[] probabilities = new float[codes.length];
                  float sum = codes.length * (codes.length + 1) / 2f;
                  for (int i = 0; i < codes.length; i++) probabilities[i] = (i + 1) / sum;
                  return new Evaluation(probabilities, null, codes.length - 1);
                }));
    Assert.assertFalse(document.json().has("temperature"));
    for (ReadDocument.Step step : document.decisions())
      Assert.assertEquals(
          step.values(), step.values().stream().sorted(Comparator.reverseOrder()).toList());
  }

  @Test
  public void aModelOfOtherRulesIsUnavailable() {
    TestReviewer.refused(
        ErrorCode.MODEL_UNAVAILABLE,
        () ->
            ReadDocument.analyze(
                TestRecords.load(Variant.TENHOU_3P, 0), new InputRecorder(Variant.TENHOU_4P)));
  }

  @Test
  public void progressRisesToTheEnd() {
    LoadedRecord record = TestRecords.load(Variant.TENHOU_4P, 0);
    List<Integer> reports = new ArrayList<>();
    ReadDocument.analyze(record, new InputRecorder(record.variant()), Runnable::run, reports::add);
    Assert.assertEquals(reports, reports.stream().sorted().toList());
    Assert.assertEquals(reports.getLast(), 99);
  }

  /** 取り消した後は、頼んであっても、まだ始まっていない判断を評価しない。 */
  @Test
  public void aStoppedAnalysisLeavesTheRestUnevaluated() {
    LoadedRecord record = TestRecords.load(Variant.TENHOU_4P, 0);
    var model = new InputRecorder(record.variant());
    Queue<Runnable> requested = new ArrayDeque<>();
    Assert.expectThrows(
        CancellationException.class,
        () ->
            ReadDocument.analyze(
                record,
                model,
                requested::add,
                percent -> {
                  requested.remove().run();
                  if (model.inputs.size() == 6) throw new CancellationException();
                }));
    Assert.assertFalse(requested.isEmpty());
    requested.forEach(Runnable::run);
    Assert.assertEquals(model.inputs.size(), 6);
  }

  /** 評価が届くのを待っている間も、取り消せる。 */
  @Test(timeOut = 30_000)
  public void anAnalysisCanBeStoppedWhileItWaits() {
    var reports = new AtomicInteger();
    Assert.expectThrows(
        CancellationException.class,
        () ->
            ReadDocument.analyze(
                TestRecords.load(Variant.TENHOU_4P, 0),
                new InputRecorder(Variant.TENHOU_4P),
                evaluation -> {},
                percent -> {
                  if (reports.incrementAndGet() == 10) throw new CancellationException();
                }));
  }

  @Test
  public void theDocumentDoesNotDependOnTheThreads() {
    LoadedRecord record = TestRecords.load(Variant.TENHOU_4P, 0);
    ReadDocument expected = ReadDocument.analyze(record, new InputRecorder(record.variant()));
    var model = new InputRecorder(record.variant());
    try (var threads = Executors.newFixedThreadPool(4)) {
      ReadDocument document = ReadDocument.analyze(record, model, threads, percent -> {});
      Assert.assertEquals(document.json(), expected.json());
      Assert.assertEquals(model.inputs.size(), expected.decisions().size());
    }
  }

  private static void assertTable(ReadDocument.Step step, String event, RecordTable table)
      throws IOException {
    Assert.assertEquals(step.event(), event, "step " + step.position());
    var text = new StringWriter();
    TableJson.table(new JsonWriter(text), table.state());
    Assert.assertEquals(
        step.table(), TestReviewer.json(text.toString()), "step " + step.position());
  }

  private static List<Integer> scores(ReadDocument.Step step) {
    return step.table().getAsJsonArray("players").asList().stream()
        .map(player -> player.getAsJsonObject().get("score").getAsInt())
        .toList();
  }

  private static List<Integer> scoresAfter(LoadedRecord record, int round) {
    return round + 1 == record.rounds().size()
        ? record.summary().finalScores()
        : Arrays.stream(record.rounds().get(round + 1).start().scores()).boxed().toList();
  }

  private static float[] uniform(int count) {
    float[] probabilities = new float[count];
    Arrays.fill(probabilities, 1f / count);
    return probabilities;
  }

  /** @param evaluate 合法手の行動の番号（合法手の順）から評価を作る */
  private static ReviewModel model(boolean valued, Function<int[], Evaluation> evaluate) {
    return new ReviewModel() {
      @Override
      public Variant variant() {
        return Variant.TENHOU_4P;
      }

      @Override
      public Double temperature() {
        return valued ? 0.5 : null;
      }

      @Override
      public Evaluation evaluate(Observation observation) {
        return evaluate.apply(
            IntStream.range(0, observation.legalActions())
                .map(i -> observation.action(i).code())
                .toArray());
      }
    };
  }
}
