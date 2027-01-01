package com.epsilon.prism.train.run;

import java.io.IOException;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.function.BooleanSupplier;
import org.slf4j.Logger;

/**
 * 起動役が起こした子のプロセスの枠。起動役が標準入力を閉じるか、端末から割り込まれたら、仕事を保存して終わる。
 *
 * <p>終了コードは、仕事を最後まで終えたら 0、合図で止まって保存できたら {@link #STOPPED}、保存できなければ 1。割り込まれた時も同じ。
 */
public final class Worker {

  /** 仕事の途中で止まる合図を受け、保存して終わった時の終了コード。JVM が自分で使う値（1・3・128 以上）とは重ねない。 */
  public static final int STOPPED = 10;

  /** 止まる合図から終わるまでに待つ、最大の秒数。 */
  public static final int GRACE_SECONDS = 30;

  /** 子のプロセスの仕事。 */
  @FunctionalInterface
  public interface Task {

    /**
     * @param stopping 止まる合図があれば真。真になったら、保存して戻る
     */
    void run(BooleanSupplier stopping) throws Exception;
  }

  private final CountDownLatch finished = new CountDownLatch(1);
  private volatile boolean stopping;

  /** 仕事が終わった時に決まる終了コード。 */
  private int exit;

  private Worker() {}

  /** 仕事をして、プロセスを終える。戻らない。 */
  public static void run(Logger log, Task task) {
    var worker = new Worker();
    Thread.ofPlatform().name("parent").daemon().start(worker::awaitParent);
    Runtime.getRuntime().addShutdownHook(new Thread(worker::finish, "finish"));
    try {
      task.run(() -> worker.stopping);
    } catch (Throwable failure) {
      fail(log, failure);
    }
    worker.exit = worker.stopping ? STOPPED : 0;
    worker.finished.countDown();
    System.exit(worker.exit);
  }

  /** 記録に理由を残し、ほかのスレッドを待たずにプロセスを終える。 */
  public static void fail(Logger log, Throwable failure) {
    log.error("The process failed", failure);
    Runtime.getRuntime().halt(1);
  }

  private void awaitParent() {
    try {
      while (System.in.read() >= 0) {}
    } catch (IOException closed) {
      // 読めなくなった時も、閉じられた時と同じに扱う。
    }
    stopping = true;
  }

  /** 仕事が終わるのを待って、割り込みの終了コードの代わりに、仕事の結果を返す。 */
  private void finish() {
    stopping = true;
    boolean saved = false;
    try {
      saved = finished.await(GRACE_SECONDS, TimeUnit.SECONDS);
    } catch (InterruptedException interrupted) {
      Thread.currentThread().interrupt();
    }
    Runtime.getRuntime().halt(saved ? exit : 1);
  }
}
