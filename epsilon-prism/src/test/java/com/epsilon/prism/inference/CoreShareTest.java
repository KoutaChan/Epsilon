package com.epsilon.prism.inference;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertSame;
import static org.testng.Assert.expectThrows;

import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicIntegerArray;
import org.testng.annotations.Test;

public class CoreShareTest {

  @Test
  public void everyTaskRunsExactlyOnceEvenWhenThereAreMoreTasksThanCores() {
    var calls = new AtomicIntegerArray(CoreShare.CORES * 3 + 1);
    CoreShare.run(calls.length(), calls::incrementAndGet);
    for (int i = 0; i < calls.length(); i++) assertEquals(calls.get(i), 1);
  }

  @Test(timeOut = 30_000)
  public void failureOnEitherThreadWaitsForTheOtherWorker() throws Exception {
    var problem = new IllegalStateException("Failed task");
    if (CoreShare.CORES == 1) {
      var failure =
          expectThrows(
              IllegalStateException.class,
              () ->
                  CoreShare.run(
                      2,
                      index -> {
                        throw problem;
                      }));
      assertSame(failure, problem);
      return;
    }
    for (boolean callerFails : new boolean[] {true, false}) {
      var running = new CompletableFuture<Void>();
      var failed = new CompletableFuture<Void>();
      var release = new CompletableFuture<Void>();
      try (var thread = Executors.newSingleThreadExecutor()) {
        var result =
            thread.submit(
                () -> {
                  Thread caller = Thread.currentThread();
                  CoreShare.run(
                      2,
                      index -> {
                        if ((Thread.currentThread() == caller) == callerFails) {
                          running.join();
                          failed.complete(null);
                          throw problem;
                        }
                        running.complete(null);
                        release.join();
                      });
                });
        try {
          failed.get(5, TimeUnit.SECONDS);
          expectThrows(TimeoutException.class, () -> result.get(100, TimeUnit.MILLISECONDS));
        } finally {
          release.complete(null);
        }
        var failure = expectThrows(ExecutionException.class, () -> result.get(5, TimeUnit.SECONDS));
        Throwable cause = failure.getCause();
        if (cause instanceof CompletionException) cause = cause.getCause();
        assertSame(cause, problem);
      }
    }
  }
}
