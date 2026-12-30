package com.epsilon.reviewer.scenario;

import com.epsilon.mahjong.engine.Boundary;
import com.epsilon.mahjong.engine.Decisions;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.record.RecordEvent;
import com.epsilon.mahjong.record.RecordedRound;
import com.epsilon.mahjong.record.ReplayDriver;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.record.LoadedRecord;
import com.epsilon.reviewer.view.RecordTable;
import com.epsilon.reviewer.view.Step;
import com.epsilon.reviewer.view.TableView;
import java.util.List;

/**
 * 牌譜にある 1 つの判断。
 *
 * @param round 判断する席から見た、判断までの記録
 * @param table 判断の時点の表示用の局面（他家の手牌も含む）
 * @param held 判断する席の純手牌の物理牌（手に入った順。ツモ牌があれば最後）
 * @param recorded 牌譜の手の行動の番号。牌譜から分からなければ {@link #UNKNOWN}
 */
record LocatedDecision(SeatRound round, TableView table, List<Integer> held, int recorded) {
  static final int UNKNOWN = -1;

  /**
   * 解析と同じように局を進め、文書での位置から判断を探す。
   *
   * @throws ReviewerException invalid_request（席が牌譜に無い）・decision_not_found
   */
  static LocatedDecision find(LoadedRecord record, ScenarioQuery query) {
    query.requireSeat(record.variant().seats());
    if (query.round() >= record.rounds().size()) throw notFound();
    RecordedRound round = record.rounds().get(query.round());
    var table = new RecordTable(round);
    var driver = new ReplayDriver(record.variant());
    var ws = new RuleWorkspace(record.variant());
    int applied = 0;
    int step = record.firstStep(query.round()) + 1;
    Boundary boundary = driver.start(round, ws);
    while (boundary == Boundary.DECISIONS) {
      for (; applied < driver.cursor(); applied++) {
        RecordEvent event = round.events().get(applied);
        table.apply(event);
        step += Step.count(event);
      }
      int slot = driver.engine().decisions().slotOf(query.seat());
      if (step == query.eventIndex() && slot >= 0)
        return new LocatedDecision(
            SeatRound.of(round, query.seat(), applied),
            table.state(),
            table.held(query.seat()),
            recorded(driver, slot));
      boundary = driver.step(ws);
    }
    throw notFound();
  }

  private static int recorded(ReplayDriver driver, int slot) {
    Decisions decisions = driver.engine().decisions();
    int choice = driver.choice(slot);
    return choice == ReplayDriver.UNOBSERVED ? UNKNOWN : decisions.legal(slot, choice);
  }

  private static ReviewerException notFound() {
    return new ReviewerException(ErrorCode.DECISION_NOT_FOUND);
  }
}
