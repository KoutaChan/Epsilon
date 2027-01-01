package com.epsilon.reviewer.review;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.observe.ObservationWriter;
import com.epsilon.agent.policy.Evaluation;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.Decisions;
import com.epsilon.mahjong.engine.SeatView;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import java.util.Comparator;
import java.util.List;
import java.util.stream.IntStream;

/**
 * 判断からモデルに渡す O を作り、モデルの評価から候補を作る。解析ももしもも、ここを通る。O は、判断する席から見える卓だけで作る。O の作業領域を持つので、
 * 同時に使えるのは 1 つのスレッドだけ。
 */
public final class DecisionEvaluator {
  /** O の作業領域として初めに用意する long の数。足りなければ広がる。 */
  private static final int INITIAL_LONGS = 256;

  private static final int PASS = Action.code(Action.Type.PASS);

  private final ReviewModel model;
  private final ObservationWriter observations;
  private final ObservationBatch batch;
  private final Observation observation;

  /** @throws ReviewerException model_unavailable（モデルが牌譜のルールを読めない） */
  public DecisionEvaluator(ReviewModel model, Variant variant) {
    if (model.variant() != variant)
      throw new ReviewerException(
          ErrorCode.MODEL_UNAVAILABLE,
          "The model reads " + model.variant() + " records, not " + variant + ".");
    this.model = model;
    observations = new ObservationWriter(variant);
    batch = new ObservationBatch(variant, INITIAL_LONGS);
    observation = new Observation(variant);
  }

  /**
   * 判断の O を作り、バッチの末尾に足す。
   *
   * @param slot 判断する席が {@code decisions} の何番目か
   */
  public void capture(SeatView view, Decisions decisions, int slot, ObservationBatch into) {
    observations.capture(view, decisions, slot, into);
  }

  /** 1 つの判断をその場で評価する。引数は {@link #rank} と同じ。 */
  public EvaluatedDecision evaluate(SeatView view, Decisions decisions, int slot, int recorded) {
    batch.clear();
    observation.bind(batch, observations.capture(view, decisions, slot, batch));
    return rank(model.evaluate(observation), view, decisions, slot, recorded);
  }

  /**
   * 評価した合法手を良い順に並べる。同じ値の手はモデルが貪欲に選ぶ手を先にし、ほかは合法手の順を保つ。
   *
   * @param evaluation この判断の評価
   * @param slot 判断する席が {@code decisions} の何番目か
   * @param recorded 牌譜の手が合法手の何番目か。牌譜から分からなければ -1
   */
  public EvaluatedDecision rank(
      Evaluation evaluation, SeatView view, Decisions decisions, int slot, int recorded) {
    if ((evaluation.values() != null) != model.valued())
      throw new IllegalStateException("The model does not evaluate as it declares.");
    float[] values = model.valued() ? losses(evaluation.values()) : evaluation.probabilities();
    int count = decisions.legalCount(slot);
    if (values.length != count)
      throw new IllegalStateException(
          "Policy evaluated " + values.length + " actions for " + count + " legal actions.");
    Comparator<Integer> bestFirst =
        Comparator.<Integer>comparingDouble(i -> model.valued() ? values[i] : -values[i])
            .thenComparing(i -> i != evaluation.greedy());
    List<Integer> order = IntStream.range(0, count).boxed().sorted(bestFirst).toList();
    return new EvaluatedDecision(
        order.stream().map(i -> Candidate.of(decisions.legal(slot, i), values[i], view)).toList(),
        order.indexOf(recorded));
  }

  /**
   * 見送りしか選べない応答の評価を、方策を呼ばずに作る。もしもの変更で、鳴きもロンもできなくなった判断に使う。
   *
   * @param recorded 牌譜の手の行動の番号
   */
  public EvaluatedDecision passOnly(int recorded) {
    return new EvaluatedDecision(
        List.of(new Candidate(PASS, model.valued() ? 0 : 1, null)), recorded == PASS ? 0 : -1);
  }

  /** 手ごとの損失（最大の価値 − 価値）。 */
  private static float[] losses(float[] values) {
    float best = Float.NEGATIVE_INFINITY;
    for (float value : values) best = Math.max(best, value);
    float[] losses = new float[values.length];
    for (int i = 0; i < values.length; i++) losses[i] = best - values[i];
    return losses;
  }
}
