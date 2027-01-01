package com.epsilon.prism.train.collect;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertSame;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import java.nio.FloatBuffer;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import org.testng.annotations.Test;

public class InferencePoolTest {
  private static long[][] rows(long... ids) {
    long[][] rows = new long[ids.length][1];
    for (int i = 0; i < ids.length; i++) rows[i][0] = ids[i];
    return rows;
  }

  @Test(timeOut = 10000)
  public void joiningRequestsPreservesRowsMasksAndProjections() throws Exception {
    var started = new CountDownLatch(1);
    var resume = new CountDownLatch(1);
    var projection = new Projection(new float[Projection.INPUT][Projection.RANK]);
    Inference port =
        (words, learners, map, answers) -> {
          started.countDown();
          resume.await();
          answers.clear(words.length);
          for (int i = 0; i < words.length; i++) {
            int value = (int) words[i][0];
            int count = 1 + value % 3;
            int width = !learners[i] ? 0 : map == null ? Projection.INPUT : Projection.RANK;
            var buffer = FloatBuffer.allocate(count * (1 + width));
            for (int k = 0; k < buffer.capacity(); k++) buffer.put(k, value * 100 + k);
            answers.put(i, count, buffer, 0, count, width);
          }
        };
    try (var pool = new InferencePool(List.of(port), 32)) {
      var first = pool.enqueue(rows(0), new boolean[] {false}, null, new Answers());
      started.await();
      var next = pool.enqueue(rows(1, 2), new boolean[] {false, true}, projection, new Answers());
      var cancelled = pool.enqueue(rows(3), new boolean[] {false}, null, new Answers());
      var last = pool.enqueue(rows(4), new boolean[] {true}, projection, new Answers());
      var full = pool.enqueue(rows(5), new boolean[] {true}, null, new Answers());
      assertTrue(cancelled.cancel(false));
      resume.countDown();
      var reused = first.get();
      assertEquals(next.get().values(0), new double[] {100, 101});
      assertEquals(next.get().width(0), 0);
      assertEquals(next.get().values(1), new double[] {200, 201, 202});
      assertEquals(last.get().width(0), Projection.RANK);
      var features = new float[Projection.RANK];
      last.get().candidate(0, 1, features);
      assertEquals(features[0], 402f + Projection.RANK);
      assertEquals(full.get().width(0), Projection.INPUT);
      assertEquals(pool.batches(), 3L);
      assertEquals(pool.rows(), 5L);
      pool.infer(rows(6, 7), new boolean[] {true, false}, null, reused);
      assertEquals(reused.values(1), new double[] {700, 701});
    }
  }

  @Test(timeOut = 10000)
  public void aFailureReachesBothCurrentAndQueuedRequests() throws Exception {
    var started = new CountDownLatch(1);
    var resume = new CountDownLatch(1);
    var error = new IllegalArgumentException("Bad input");
    Inference port =
        (words, learners, projection, answers) -> {
          started.countDown();
          resume.await();
          throw error;
        };
    try (var pool = new InferencePool(List.of(port), 1)) {
      var first = pool.enqueue(rows(1), new boolean[1], null, new Answers());
      started.await();
      var next = pool.enqueue(rows(2), new boolean[1], null, new Answers());
      resume.countDown();
      for (var result : List.of(first, next))
        assertSame(expectThrows(ExecutionException.class, result::get).getCause(), error);
      assertSame(
          expectThrows(
                  IllegalStateException.class,
                  () -> pool.infer(rows(3), new boolean[1], null, new Answers()))
              .getCause(),
          error);
    }
  }

  @Test(timeOut = 10000)
  public void closingReleasesEveryWaitingThread() throws Exception {
    var started = new CountDownLatch(2);
    Inference port =
        (words, learners, projection, answers) -> {
          started.countDown();
          new CountDownLatch(1).await();
        };
    var pool = new InferencePool(List.of(port, port), 1);
    var a = pool.enqueue(rows(1), new boolean[1], null, new Answers());
    var b = pool.enqueue(rows(2), new boolean[1], null, new Answers());
    var c = pool.enqueue(rows(3), new boolean[1], null, new Answers());
    try (pool) {
      started.await();
    }
    for (var request : List.of(a, b, c)) assertTrue(request.isCompletedExceptionally());
  }
}
