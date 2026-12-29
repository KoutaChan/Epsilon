package com.epsilon.reviewer;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

/** テストが {@link #open} するまで、{@link #run} を呼んだスレッドを待たせる門。 */
public final class Gate implements Runnable {
  private final CountDownLatch reached = new CountDownLatch(1);
  private final CountDownLatch opened = new CountDownLatch(1);

  @Override
  public void run() {
    reached.countDown();
    await(opened);
  }

  /** 誰かが門に着くのを待つ。 */
  public void awaitArrival() {
    await(reached);
  }

  public void open() {
    opened.countDown();
  }

  private static void await(CountDownLatch latch) {
    try {
      if (!latch.await(30, TimeUnit.SECONDS)) throw new AssertionError("The gate stayed closed.");
    } catch (InterruptedException stopped) {
      Thread.currentThread().interrupt();
      throw new AssertionError(stopped);
    }
  }
}
