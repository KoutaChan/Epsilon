package com.epsilon.reviewer.model;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.policy.Evaluation;
import com.epsilon.agent.policy.Policy;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import java.util.OptionalDouble;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.locks.ReentrantLock;

/**
 * 開いたモデル 1 つ。方策は最初に借りた呼び出しが開き、同じモデルを借りたほかの呼び出しはそれを待つ。評価は公平なロックで 1 つずつ行う。
 * 貸し出しの数と最後に使った時刻は同期しないので、{@link ModelRegistry} が自分のロックの中で読み書きする。
 */
final class OpenModel {
  private final ModelEntry entry;
  private final ReentrantLock evaluation = new ReentrantLock(true);
  private final CompletableFuture<Policy> policy = new CompletableFuture<>();
  private int leases;
  private long lastUsed = System.nanoTime();

  OpenModel(ModelEntry entry) {
    this.entry = entry;
  }

  ModelEntry entry() {
    return entry;
  }

  /** 開いた方策を渡し、待っている呼び出しを進める。 */
  void opened(Policy opened) {
    policy.complete(opened);
  }

  /** 開けなかったことを、待っている呼び出しに伝える。 */
  void failed(Throwable failure) {
    policy.completeExceptionally(failure);
  }

  /**
   * 方策が開くのを待つ。
   *
   * @throws ReviewerException model_unavailable（開けなかった）、shutting_down（待っている間に割り込まれた）
   */
  void await() {
    try {
      policy.get();
    } catch (InterruptedException failure) {
      Thread.currentThread().interrupt();
      throw new ReviewerException(ErrorCode.SHUTTING_DOWN);
    } catch (ExecutionException failure) {
      throw new ReviewerException(ErrorCode.MODEL_UNAVAILABLE);
    }
  }

  /** 開いた方策で 1 つの判断を評価する。ほかの評価が終わるのを、来た順に待つ。 */
  Evaluation evaluate(Observation observation) {
    evaluation.lock();
    try {
      return policy.resultNow().evaluate(observation);
    } finally {
      evaluation.unlock();
    }
  }

  /** 開いた方策の温度。方策が温度を持たなければ empty。 */
  OptionalDouble temperature() {
    return policy.resultNow().temperature();
  }

  /** 貸し出しを 1 つ数える。 */
  void lend() {
    leases++;
  }

  /** 開けずに終わった貸し出しを取り消す。最後に使った時刻は変えない。 */
  void withdraw() {
    leases--;
  }

  /** 貸し出しが 1 つ返った。最後に使った時刻を今にする。 */
  void returned() {
    leases--;
    lastUsed = System.nanoTime();
  }

  /** 貸し出しが無く、方策を開き終えている（開けなかったものも含む）なら true。 */
  boolean idle() {
    return leases == 0 && policy.isDone();
  }

  /** 最後に使った時刻（{@link System#nanoTime} の値）。 */
  long lastUsed() {
    return lastUsed;
  }

  /**
   * 方策を閉じる。
   *
   * @return 閉じたなら true。方策を開けていなければ何もせず false
   */
  boolean close() {
    if (policy.state() != CompletableFuture.State.SUCCESS) return false;
    policy.resultNow().close();
    return true;
  }
}
