package com.epsilon.reviewer.analysis;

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

/**
 * 牌譜の手のとおりに局を進め、全ての判断を評価して文書に書く。エンジン（推論に渡す、席から見える卓）と表示用の卓（他家の伏せた牌まで持つ）を並べて
 * 進める。判断は、エンジンがまだ適用していない最初のイベントの前に書く。
 */
public final class Analysis {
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
   * 牌譜を解析し、文書を最後まで書く。
   *
   * @throws ReviewerException model_unavailable（モデルが牌譜のルールを読めない）
   * @throws CancellationException {@code progress} が取り消しを伝えた
   */
  public static void run(
      LoadedRecord record, ReviewModel model, Progress progress, ResultWriter writer)
      throws IOException {
    var analysis = new Analysis(record, model, progress, writer);
    for (RecordedRound round : record.rounds()) analysis.round(round);
    writer.finish();
  }

  private void round(RecordedRound round) throws IOException {
    var table = new RecordTable(round);
    writer.startRound(round.start().round(), round.start().honba(), table.dealer(), table.state());
    List<RecordEvent> events = round.events();
    int applied = 0;
    Boundary boundary = driver.start(round, ws);
    while (boundary == Boundary.DECISIONS) {
      while (applied < driver.cursor()) apply(table, events.get(applied++));
      decisions();
      boundary = driver.step(ws);
    }
    while (applied < events.size()) apply(table, events.get(applied++));
    result(table, round.result(), driver.engine().roundEnd());
    writer.step(Step.END_KYOKU, table.state());
  }

  private void decisions() throws IOException {
    Engine engine = driver.engine();
    Decisions decisions = engine.decisions();
    for (int slot = 0; slot < decisions.size(); slot++) {
      report();
      int seat = decisions.seat(slot);
      int choice = driver.choice(slot);
      writer.decision(
          seat,
          evaluator.evaluate(
              engine.view(seat), decisions, slot, choice == ReplayDriver.UNOBSERVED ? -1 : choice));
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
