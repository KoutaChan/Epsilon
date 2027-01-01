package com.epsilon.reviewer.analysis;

import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.mahjong.engine.Boundary;
import com.epsilon.mahjong.engine.Decisions;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.engine.RoundEnd;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.record.RecordEvent;
import com.epsilon.mahjong.record.RecordedRound;
import com.epsilon.mahjong.record.ReplayDriver;
import com.epsilon.mahjong.record.RoundResult;
import com.epsilon.reviewer.document.ResultWriter;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.record.LoadedRecord;
import com.epsilon.reviewer.review.DecisionEvaluator;
import com.epsilon.reviewer.review.ReviewModel;
import com.epsilon.reviewer.view.RecordTable;
import com.epsilon.reviewer.view.Step;
import com.epsilon.reviewer.view.WinView;
import java.io.IOException;
import java.util.List;
import java.util.concurrent.CancellationException;
import java.util.concurrent.Executor;

/**
 * 牌譜の手のとおりに局を進め、全ての判断を評価して文書に書く。牌譜は 2 回再生する。1 回目で全ての判断の O を集めて評価を頼み、2 回目で、届いた評価を
 * 順に書く。
 *
 * <p>書くときは、エンジン（推論に渡す、席から見える卓）と表示用の卓（他家の伏せた牌まで持つ）を並べて進める。判断は、エンジンがまだ適用していない最初の
 * イベントの前に書く。
 */
public final class Analysis {
  /** 全ての判断の O に、初めに用意する long の数。足りなければ広がる。 */
  private static final int INITIAL_LONGS = 1 << 16;

  private final LoadedRecord record;
  private final Progress progress;
  private final ResultWriter writer;
  private final DecisionEvaluator evaluator;
  private final ReplayDriver driver;
  private final RuleWorkspace ws;

  private Analysis(LoadedRecord record, ReviewModel model, Progress progress, ResultWriter writer) {
    this.record = record;
    this.progress = progress;
    this.writer = writer;
    evaluator = new DecisionEvaluator(model, record.variant());
    driver = new ReplayDriver(record.variant());
    ws = new RuleWorkspace(record.variant());
  }

  /**
   * 牌譜を解析し、文書を最後まで書く。例外で終わるときは、始まった評価がまだ続いていることがある。
   *
   * @param evaluators 判断を評価するスレッド
   * @throws ReviewerException model_unavailable（モデルが牌譜のルールを読めない）
   * @throws CancellationException {@code progress} が取り消しを伝えた
   */
  public static void run(
      LoadedRecord record,
      ReviewModel model,
      Executor evaluators,
      Progress progress,
      ResultWriter writer)
      throws IOException {
    var analysis = new Analysis(record, model, progress, writer);
    try (var evaluations = new PendingEvaluations(analysis.capture(), model, evaluators)) {
      for (RecordedRound round : record.rounds()) analysis.round(round, evaluations);
    }
    writer.finish();
  }

  /** 全ての判断の O を、評価を受け取る順に集める。 */
  private ObservationBatch capture() {
    var captured = new ObservationBatch(record.variant(), INITIAL_LONGS);
    for (RecordedRound round : record.rounds()) {
      Boundary boundary = driver.start(round, ws);
      while (boundary == Boundary.DECISIONS) {
        Decisions decisions = driver.engine().decisions();
        for (int slot = 0; slot < decisions.size(); slot++)
          evaluator.capture(driver.engine().view(decisions.seat(slot)), decisions, slot, captured);
        boundary = driver.step(ws);
      }
    }
    return captured;
  }

  private void round(RecordedRound round, PendingEvaluations evaluations) throws IOException {
    var table = new RecordTable(round);
    writer.startRound(round.start().round(), round.start().honba(), table.dealer(), table.state());
    List<RecordEvent> events = round.events();
    int applied = 0;
    Boundary boundary = driver.start(round, ws);
    while (boundary == Boundary.DECISIONS) {
      while (applied < driver.cursor()) apply(table, events.get(applied++));
      decisions(evaluations);
      boundary = driver.step(ws);
    }
    while (applied < events.size()) apply(table, events.get(applied++));
    result(table, round.result(), driver.engine().roundEnd());
    writer.step(Step.END_KYOKU, table.state());
  }

  private void decisions(PendingEvaluations evaluations) throws IOException {
    Engine engine = driver.engine();
    Decisions decisions = engine.decisions();
    for (int slot = 0; slot < decisions.size(); slot++) {
      int seat = decisions.seat(slot);
      int choice = driver.choice(slot);
      writer.decision(
          seat,
          evaluator.rank(
              evaluations.next(this::report),
              engine.view(seat),
              decisions,
              slot,
              choice == ReplayDriver.UNOBSERVED ? -1 : choice));
    }
  }

  private void apply(RecordTable table, RecordEvent event) throws IOException {
    Step step = Step.of(event);
    if (Step.declaresRiichi(event))
      writer.step(new Step(Step.Kind.REACH, step.actor()), table.state());
    table.apply(event);
    writer.step(step, table.state());
    report();
  }

  private void result(RecordTable table, RoundResult result, RoundEnd end) throws IOException {
    for (int index = 0; index < result.wins().size(); index++) {
      table.settleWin(end, index);
      writer.win(WinView.of(table, result, end, index), table.state());
    }
    if (result.win()) return;
    table.settleDraw(end);
    writer.draw(table.state());
  }

  private void report() {
    progress.update(Math.min(99, writer.position() * 100 / record.stepCount()));
  }
}
