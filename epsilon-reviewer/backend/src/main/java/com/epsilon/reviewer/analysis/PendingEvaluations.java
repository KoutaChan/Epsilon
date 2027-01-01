package com.epsilon.reviewer.analysis;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.policy.Evaluation;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.review.ReviewModel;
import java.util.ArrayDeque;
import java.util.Queue;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

/** ほかのスレッドに頼んだ評価。頼んだ順に受け取る。 */
final class PendingEvaluations implements AutoCloseable {
  /** 評価が届くのを待つ間に、待つのをやめるかを確かめる間隔（ミリ秒）。 */
  private static final long CHECK_MILLIS = 50;

  private final Queue<CompletableFuture<Evaluation>> evaluations = new ArrayDeque<>();

  /** 全ての判断の評価を、番号の順に 1 つずつ頼む。 */
  PendingEvaluations(ObservationBatch decisions, ReviewModel model, Executor evaluators) {
    for (int i = 0; i < decisions.size(); i++) {
      int index = i;
      evaluations.add(
          CompletableFuture.supplyAsync(
              () -> model.evaluate(new Observation(decisions.variant()).bind(decisions, index)),
              evaluators));
    }
  }

  /**
   * 次の判断の評価を受け取る。届いていなければ待つ。評価の失敗は、ここで投げる。
   *
   * @param check 待つ間に繰り返し呼ぶ。例外を投げれば、待つのをやめる
   */
  Evaluation next(Runnable check) {
    Evaluation evaluation = await(evaluations.element(), check);
    evaluations.remove();
    return evaluation;
  }

  private static Evaluation await(CompletableFuture<Evaluation> evaluation, Runnable check) {
    while (true) {
      check.run();
      try {
        return evaluation.get(CHECK_MILLIS, TimeUnit.MILLISECONDS);
      } catch (TimeoutException late) {
        // 待つのをやめるかを確かめて、また待つ。
      } catch (InterruptedException stopped) {
        Thread.currentThread().interrupt();
        throw new CancellationException("Interrupted while waiting for an evaluation.");
      } catch (ExecutionException failure) {
        if (failure.getCause() instanceof ReviewerException refused) throw refused;
        throw new IllegalStateException(failure.getCause());
      }
    }
  }

  /** まだ始まっていない評価をやめる。始まった評価は、終わるのを待たない。 */
  @Override
  public void close() {
    evaluations.forEach(evaluation -> evaluation.cancel(false));
  }
}
