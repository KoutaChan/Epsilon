package com.epsilon.reviewer.scenario;

import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.Decisions;
import com.epsilon.mahjong.engine.Legal;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.engine.SeatTable;
import com.epsilon.mahjong.engine.SeatView;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.review.DecisionEvaluator;
import com.epsilon.reviewer.review.EvaluatedDecision;
import com.epsilon.reviewer.review.ReviewModel;
import java.util.List;
import java.util.stream.IntStream;

/** 1 つの判断を、局面を変えて評価し直す。局面は、変更した局を判断する席から見える卓で再生して作る。 */
final class Scenario {
  private final LocatedDecision decision;
  private final ReviewModel model;
  private final DecisionEvaluator evaluator;
  private final SeatTable table;
  private final List<ScenarioWarning> warnings;

  private Scenario(LocatedDecision decision, ScenarioEdits edits, ReviewModel model) {
    this.decision = decision;
    this.model = model;
    SeatRound recorded = decision.round();
    evaluator = new DecisionEvaluator(model, recorded.variant());
    var ws = new RuleWorkspace(recorded.variant());
    SeatTable unchanged = recorded.replay(ws);
    if (edits.equals(ScenarioEdits.NONE)) {
      table = unchanged;
      warnings = List.of();
    } else {
      table = NukiSearch.find(recorded, EditChecker.check(decision, edits), ws).replay(ws);
      warnings = Situation.of(unchanged.view()).changesTo(Situation.of(table.view()));
    }
  }

  /**
   * @param call 鳴いたとするチー・ポンの行動の番号。鳴かなければ null
   * @throws ReviewerException invalid_request・invalid_edit・model_unavailable
   */
  static ScenarioAnswer answer(
      LocatedDecision decision, ScenarioEdits edits, Integer call, ReviewModel model) {
    var scenario = new Scenario(decision, edits, model);
    return call == null ? scenario.decide() : scenario.call(call);
  }

  /** 変更で鳴きもロンもできなくなった応答は、見送るしかない。 */
  private ScenarioAnswer decide() {
    EvaluatedDecision evaluated =
        table.decisions().size() == 0
            ? evaluator.passOnly(decision.recorded())
            : evaluator.evaluate(table.view(), table.decisions(), 0, legal(decision.recorded()));
    return new ScenarioAnswer(evaluated, model.temperature(), null, warnings);
  }

  /** 鳴いた後の打牌を評価する。この打牌は牌譜に無いので、選んだ手は付かない。大明槓は、嶺上牌が分からないので扱わない。 */
  private ScenarioAnswer call(int code) {
    if (legal(code) < 0)
      throw ScenarioEdits.invalid("call: the call is not a legal response at the decision.");
    Action.Type type = Action.of(code).type();
    if (type != Action.Type.CHI && type != Action.Type.PON)
      throw ScenarioEdits.invalid("call: only a chi or a pon is followed by a discard.");
    table.call(table.seat(), Legal.callMeld(table.view(), code));
    requireWritable(table.view());
    return new ScenarioAnswer(
        evaluator.evaluate(table.view(), table.decisions(), 0, -1),
        model.temperature(),
        CalledTable.of(table.view(), decision.table()),
        warnings);
  }

  /** その行動が合法手の何番目か。合法でなければ -1。 */
  private int legal(int code) {
    Decisions decisions = table.decisions();
    if (decisions.size() == 0) return -1;
    return IntStream.range(0, decisions.legalCount(0))
        .filter(index -> decisions.legal(0, index) == code)
        .findFirst()
        .orElse(-1);
  }

  /** 鳴いた宣言牌の立直は、鳴いた時に成立する。その立直棒を加えた供託と点も、O に書ける範囲にあることを確かめる。 */
  private static void requireWritable(SeatView view) {
    Variant variant = view.variant();
    int max = ScenarioLimits.maxKyotaku(variant);
    if (view.kyotaku() > max)
      throw ScenarioEdits.invalid(
          "call: the riichi deposit at the call puts kyotaku above " + max + ".");
    for (int seat = 0; seat < variant.seats(); seat++)
      if (view.score(seat) < ScenarioLimits.MIN_SCORE)
        throw ScenarioEdits.invalid(
            "call: the riichi deposit at the call puts the score of seat "
                + seat
                + " out of range.");
  }
}
