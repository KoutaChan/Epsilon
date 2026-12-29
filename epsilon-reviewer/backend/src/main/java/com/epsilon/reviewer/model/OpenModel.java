package com.epsilon.reviewer.model;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.policy.Evaluation;
import com.epsilon.agent.policy.Policy;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Future;
import java.util.concurrent.FutureTask;
import java.util.concurrent.locks.ReentrantLock;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/** 開いたモデル 1 つ。{@code leases} と {@code lastUsed} は {@link ModelRegistry} が自分のロックの中で読み書きする。 */
final class OpenModel {
  private static final Logger LOG = LoggerFactory.getLogger(OpenModel.class);

  final RegisteredModel registered;
  private final FutureTask<Policy> policy;
  private final ReentrantLock evaluation = new ReentrantLock(true);

  /** 貸し出している数。 */
  int leases;

  /** 最後に返された時刻（{@link System#nanoTime} の値）。 */
  long lastUsed = System.nanoTime();

  OpenModel(RegisteredModel registered) {
    this.registered = registered;
    policy = new FutureTask<>(registered::open);
  }

  /**
   * 方策を開く。ほかの呼び出しが開いている途中なら、開き終わるのを待つ。
   *
   * @throws ReviewerException model_unavailable・shutting_down（待っている間に割り込まれた）
   */
  void open() {
    policy.run();
    try {
      policy.get();
    } catch (InterruptedException stopped) {
      Thread.currentThread().interrupt();
      throw new ReviewerException(ErrorCode.SHUTTING_DOWN);
    } catch (ExecutionException failure) {
      if (failure.getCause() instanceof ReviewerException refused)
        throw new ReviewerException(refused.code(), refused.getMessage());
      throw new IllegalStateException(failure.getCause());
    }
  }

  /** 開くのに失敗したか。もう一度開くには、新しく作り直す。 */
  boolean failed() {
    return policy.state() == Future.State.FAILED;
  }

  /** 1 つの判断を評価する。ほかの評価が終わるのを、来た順に待つ。 */
  Evaluation evaluate(Observation observation) {
    evaluation.lock();
    try {
      return policy.resultNow().evaluate(observation);
    } finally {
      evaluation.unlock();
    }
  }

  /** 価値から表示の確率を作る温度。models.json に書いた値か、無ければ方策の値。価値を返さないモデルでは null。 */
  Double temperature() {
    if (!registered.declared().valued()) return null;
    Double written = registered.declared().options().temperature();
    return written != null ? written : policy.resultNow().temperature().orElseThrow();
  }

  /** 開いた方策を閉じる。開けていなければ何もしない。 */
  void close() {
    if (policy.state() != Future.State.SUCCESS) return;
    try {
      policy.resultNow().close();
      LOG.info("Closed model {}.", registered.key());
    } catch (RuntimeException failure) {
      LOG.warn("Could not close the model {}.", registered.key(), failure);
    }
  }
}
