package com.epsilon.agent.policy;

import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;
import java.util.concurrent.TimeUnit;
import java.util.function.Supplier;

/**
 * 方策がバッチと出力配列を使い終えたことを知らせる。取り消しも、呼び出し側からの完了も受け付けない。
 *
 * <p>待つ時間だけを制限するときは {@link #get(long, TimeUnit)} を使う。時間切れで戻っても、完了まで配列は方策が使う。
 */
public final class BatchCompletion extends CompletableFuture<Void> {

  /** @param work 入出力を使い終え、後始末まで済むと完了する方策内部の計算 */
  public BatchCompletion(CompletableFuture<Void> work) {
    work.whenComplete(
        (done, failure) -> {
          if (failure == null) super.complete(null);
          else super.completeExceptionally(failure);
        });
  }

  @Override
  public boolean cancel(boolean mayInterruptIfRunning) {
    return false;
  }

  @Override
  public boolean complete(Void value) {
    return false;
  }

  @Override
  public boolean completeExceptionally(Throwable failure) {
    return false;
  }

  private static UnsupportedOperationException readOnly() {
    return new UnsupportedOperationException("Only the policy can complete the batch");
  }

  @Override
  public void obtrudeValue(Void value) {
    throw readOnly();
  }

  @Override
  public void obtrudeException(Throwable failure) {
    throw readOnly();
  }

  @Override
  public CompletableFuture<Void> completeAsync(Supplier<? extends Void> supplier) {
    throw readOnly();
  }

  @Override
  public CompletableFuture<Void> completeAsync(
      Supplier<? extends Void> supplier, Executor executor) {
    throw readOnly();
  }

  @Override
  public CompletableFuture<Void> orTimeout(long timeout, TimeUnit unit) {
    throw readOnly();
  }

  @Override
  public CompletableFuture<Void> completeOnTimeout(Void value, long timeout, TimeUnit unit) {
    throw readOnly();
  }
}
