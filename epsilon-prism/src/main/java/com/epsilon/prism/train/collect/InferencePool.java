package com.epsilon.prism.train.collect;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.LongAdder;

/** 同じネットワークへの要求を最長 150 µs 待ってまとめ、窓口ごとに 1 本のスレッドで進める。 */
final class InferencePool implements Inference, AutoCloseable {
  private record Request(
      long[][] words,
      boolean[] learners,
      Projection projection,
      Answers answers,
      CompletableFuture<Answers> done) {}

  private final BlockingQueue<Request> queue = new LinkedBlockingQueue<>();
  private final ExecutorService workers;
  private final int limit;
  private Throwable failure;
  private final LongAdder rows = new LongAdder();
  private final LongAdder batches = new LongAdder();
  private final LongAdder nanos = new LongAdder();

  InferencePool(List<Inference> ports, int limit) {
    this.limit = limit;
    workers = Executors.newFixedThreadPool(ports.size());
    for (var port : ports) workers.execute(() -> serve(port));
  }

  @Override
  public void infer(long[][] words, boolean[] learners, Projection projection, Answers answers)
      throws InterruptedException {
    var done = enqueue(words, learners, projection, answers);
    try {
      done.get();
    } catch (InterruptedException interrupted) {
      done.cancel(false);
      throw interrupted;
    } catch (ExecutionException problem) {
      throw new IllegalStateException("Inference failed", problem.getCause());
    }
  }

  /** 取り消した要求は捨てる。既に始まっている時は答えの領域を使い回さないこと。 */
  synchronized CompletableFuture<Answers> enqueue(
      long[][] words, boolean[] learners, Projection projection, Answers answers) {
    if (failure != null) throw new IllegalStateException("Inference stopped", failure);
    var done = new CompletableFuture<Answers>();
    queue.add(new Request(words, learners, projection, answers, done));
    return done;
  }

  private void serve(Inference port) {
    var group = new ArrayList<Request>();
    var joined = new Answers();
    try {
      while (!Thread.currentThread().isInterrupted()) {
        group.clear();
        var first = queue.take();
        if (first.done.isCancelled()) continue;
        group.add(first);
        int count = first.words.length;
        long deadline = System.nanoTime() + 150_000;
        while (count < limit) {
          var next = queue.poll(Math.max(0L, deadline - System.nanoTime()), TimeUnit.NANOSECONDS);
          if (next == null) break;
          if (next.done.isCancelled()) continue;
          group.add(next);
          count += next.words.length;
        }
        // 射影の有無や種類が違えば分ける。束の組み方で射影の計算場所が変わると丸めも変わる。
        for (int from = 0; from < group.size(); ) {
          int to = from + 1;
          int size = group.get(from).words.length;
          while (to < group.size() && group.get(to).projection == group.get(from).projection) {
            size += group.get(to++).words.length;
          }
          submit(port, group, from, to, size, joined);
          from = to;
        }
      }
    } catch (Throwable problem) {
      stop(problem);
      for (var request : group) request.done.completeExceptionally(failure);
    }
  }

  private void submit(
      Inference port, List<Request> group, int from, int to, int count, Answers joined)
      throws Exception {
    var first = group.get(from);
    long[][] words = first.words;
    boolean[] learners = first.learners;
    boolean single = to == from + 1;
    if (!single) {
      words = new long[count][];
      learners = new boolean[count];
      int at = 0;
      for (int i = from; i < to; i++) {
        var request = group.get(i);
        int n = request.words.length;
        System.arraycopy(request.words, 0, words, at, n);
        System.arraycopy(request.learners, 0, learners, at, n);
        at += n;
      }
    }
    var answers = single ? first.answers : joined;
    long start = System.nanoTime();
    port.infer(words, learners, first.projection, answers);
    nanos.add(System.nanoTime() - start);
    if (answers.rows() != count)
      throw new IllegalStateException("Expected " + count + " rows, received " + answers.rows());
    batches.increment();
    rows.add(count);
    int at = 0;
    for (int i = from; i < to; i++) {
      var request = group.get(i);
      if (!single) request.answers.copy(joined, at, request.words.length);
      at += request.words.length;
      request.done.complete(request.answers);
    }
  }

  private synchronized void stop(Throwable problem) {
    if (failure != null) return;
    failure = problem;
    workers.shutdownNow();
    for (Request request; (request = queue.poll()) != null; )
      request.done.completeExceptionally(problem);
  }

  long rows() {
    return rows.sum();
  }

  long batches() {
    return batches.sum();
  }

  double seconds() {
    return nanos.sum() * 1e-9;
  }

  @Override
  public void close() {
    stop(new IllegalStateException("Closed inference pool"));
    workers.close();
  }
}
