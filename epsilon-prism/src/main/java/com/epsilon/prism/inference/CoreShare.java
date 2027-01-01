package com.epsilon.prism.inference;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;
import java.util.concurrent.Executors;
import java.util.concurrent.Semaphore;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.IntConsumer;

/**
 * 互いに独立な仕事を、空いているコアに分けて同時に進める。コアはプロセス全体で数えるので、多くのスレッドから同時に呼んでも、計算するスレッドが
 * コアの数を大きく超えることはない。
 */
final class CoreShare {

  static final int CORES = Runtime.getRuntime().availableProcessors();

  private static final Semaphore IDLE_CORES = new Semaphore(CORES);

  /** 計算のスレッド。空いているスレッドを使い回す。 */
  static final Executor THREADS =
      Executors.newCachedThreadPool(
          Thread.ofPlatform().daemon().name("prism-inference-", 0).factory());

  private CoreShare() {}

  /**
   * 仕事を全て終えてから戻る。呼び出したスレッドも仕事をする。空いているコアが無ければ、呼び出したスレッドだけで順に進める。
   *
   * @param tasks 仕事の数
   * @param task 番号（0 以上 tasks 未満）の仕事をする処理
   */
  static void run(int tasks, IntConsumer task) {
    var next = new AtomicInteger();
    Runnable worker =
        () -> {
          for (int i = next.getAndIncrement(); i < tasks; i = next.getAndIncrement()) {
            task.accept(i);
          }
        };
    boolean counted = IDLE_CORES.tryAcquire();
    List<CompletableFuture<Void>> helpers = new ArrayList<>();
    try {
      while (helpers.size() < tasks - 1 && IDLE_CORES.tryAcquire()) helpers.add(help(worker));
      worker.run();
    } finally {
      for (var helper : helpers) helper.exceptionally(failure -> null).join();
      if (counted) IDLE_CORES.release();
    }
    for (var helper : helpers) helper.join();
  }

  /** 取った 1 つのコアで仕事を手伝い、終わったらコアを返す。 */
  private static CompletableFuture<Void> help(Runnable worker) {
    try {
      return CompletableFuture.runAsync(worker, THREADS)
          .whenComplete((done, failure) -> IDLE_CORES.release());
    } catch (RuntimeException | Error rejected) {
      IDLE_CORES.release();
      throw rejected;
    }
  }
}
