package com.epsilon.reviewer.scenario;

import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.document.ReadDocument;
import com.epsilon.reviewer.json.Json;
import com.epsilon.reviewer.json.StrictRecords;
import com.epsilon.reviewer.record.LoadedRecord;
import com.epsilon.reviewer.review.InputRecorder;
import com.epsilon.reviewer.review.ReviewModel;
import com.google.gson.JsonObject;
import java.util.List;

/**
 * 牌譜の判断 1 つ。
 *
 * @param decision 解析の文書での判断
 */
record Position(LoadedRecord record, ReadDocument.Step decision) {
  /** 席 {@code seat} の {@code index} 番目（0 から）の判断。 */
  static Position of(LoadedRecord record, int seat, int index) {
    return new Position(
        record,
        decisions(record).stream()
            .filter(decision -> decision.seat() == seat)
            .skip(index)
            .findFirst()
            .orElseThrow());
  }

  /** 牌譜の最後の判断。 */
  static Position last(LoadedRecord record) {
    return new Position(record, decisions(record).getLast());
  }

  static List<ReadDocument.Step> decisions(LoadedRecord record) {
    return ReadDocument.analyze(record, new InputRecorder(record.variant())).decisions();
  }

  /** @param edits 変更の JSON。文字列は ' で囲んでもよい */
  ScenarioQuery query(String edits, Integer call) {
    return new ScenarioQuery(
        decision.round(),
        decision.position(),
        decision.seat(),
        StrictRecords.read(TestReviewer.json(edits), ScenarioEdits.class),
        call);
  }

  LocatedDecision located() {
    return LocatedDecision.find(record, query("{}", null));
  }

  ScenarioAnswer answer(String edits, Integer call, ReviewModel model) {
    ScenarioQuery query = query(edits, call);
    return Scenario.answer(LocatedDecision.find(record, query), query.edits(), query.call(), model);
  }

  /** 変更した局面で、モデルが受け取る O。 */
  long[] input(String edits) {
    var model = new InputRecorder(record.variant());
    answer(edits, null, model);
    return model.inputs.getLast();
  }

  /** 変更した局面の答えの JSON。 */
  JsonObject json(String edits, Integer call) {
    return TestReviewer.json(Json.write(answer(edits, call, new InputRecorder(record.variant()))));
  }

  @Override
  public String toString() {
    return "seat " + decision.seat() + " at " + decision.position();
  }
}
