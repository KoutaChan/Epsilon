package com.epsilon.prism.train.learn;

import ai.djl.ndarray.NDManager;
import ai.djl.pytorch.engine.PtEvent;
import ai.djl.pytorch.engine.PtStream;
import com.epsilon.base.torch.Torch;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
import java.util.Queue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.locks.LockSupport;

/** ネットワークをストリームに順に割り当て、GPU の計算と次の入力の転送を重ねる。 */
final class GpuQueue implements AutoCloseable {
  /** 1 本のストリームに終わりを待たずに積む歩の数。 */
  private static final int AHEAD = 2;

  /** 主軸を求め直している本をほかの本が待たずに進めるように、先に送る歩の数。 */
  private static final int SENT = 12;

  private static final long POLL_NANOS = 200_000;

  @FunctionalInterface
  interface Operation<E extends Exception> {
    void run(int network, long stream) throws E;
  }

  /** 1 本のストリームに、専用のスレッドから順に計算を積む。 */
  private static final class Lane implements AutoCloseable {
    final PtStream stream;
    private final ExecutorService thread;
    private final Queue<PtEvent> pending = new ArrayDeque<>();

    Lane(PtStream stream, int index) {
      this.stream = stream;
      thread =
          Executors.newSingleThreadExecutor(
              Thread.ofPlatform().daemon().name("network-stream-" + index).factory());
    }

    CompletableFuture<PtEvent> submit(Runnable step) {
      return CompletableFuture.supplyAsync(
          () -> {
            try (var ignored = stream.openScope()) {
              if (pending.size() == AHEAD) await(pending.remove());
              try {
                step.run();
                // 先積みの制限と、転送した入力の解放とで、別々のスレッドが印を待つ。
                pending.add(mark());
                return mark();
              } catch (RuntimeException | Error failure) {
                // 例外の前に積んだ演算も入力を読む。
                await(mark());
                throw failure;
              }
            }
          },
          thread);
    }

    private PtEvent mark() {
      var end = stream.newEvent();
      end.record();
      return end;
    }

    @Override
    public void close() {
      thread.close();
      try (stream;
          var ignored = stream.openScope()) {
        // 作成・復元の直後に閉じる時には、歩の終わりの印がまだ無い。
        pending.add(mark());
        var failures = new Failures();
        while (!pending.isEmpty()) failures.run(() -> await(pending.remove()));
        failures.check();
      }
    }
  }

  /** 入力を読むストリームの全てが終わってから、転送先を閉じる。 */
  private record Flight(NDManager inputs, List<CompletableFuture<PtEvent>> ends) {
    void finish() {
      try (inputs) {
        var failures = new Failures();
        for (var end : ends) failures.run(() -> await(end.join()));
        failures.check();
      }
    }
  }

  /** どの本が失敗しても、残りの本の終了を待つ。 */
  private static final class Failures {
    private RuntimeException first;

    void run(Runnable action) {
      try {
        action.run();
      } catch (RuntimeException failure) {
        if (first == null) first = failure;
        else if (first != failure) first.addSuppressed(failure);
      }
    }

    void check() {
      if (first != null) throw first;
    }
  }

  private static void await(PtEvent end) {
    try (end) {
      while (!end.isComplete()) LockSupport.parkNanos(POLL_NANOS);
    }
  }

  private final NDManager owner;
  private final List<Lane> lanes = new ArrayList<>();
  private final Queue<Flight> flights = new ArrayDeque<>();
  private final int networks;

  GpuQueue(NDManager owner, int streams, int networks) {
    this.owner = owner;
    this.networks = networks;
    try {
      for (int i = 0; i < Math.min(streams, networks); i++) {
        lanes.add(new Lane(Torch.stream(owner.getDevice()), i));
      }
    } catch (RuntimeException | Error failure) {
      close();
      throw failure;
    }
  }

  /** 進行中の歩を終え、呼び出し元のスレッドで本の順に読む。 */
  <E extends Exception> void each(Operation<E> operation) throws E {
    finish();
    for (int k = 0; k < networks; k++) {
      var stream = lanes.get(k % lanes.size()).stream;
      try (var ignored = stream.openScope()) {
        operation.run(k, stream.getId());
      }
    }
  }

  void step(
      List<NetworkUpdate> updates,
      TrainingInputs source,
      List<Step> steps,
      long time,
      double scale,
      boolean cooling) {
    while (flights.size() >= SENT) flights.remove().finish();
    var flight = new Flight(owner.newSubManager(), new ArrayList<>());
    flights.add(flight);
    var batches = steps.stream().map(step -> source.send(flight.inputs(), step)).toList();
    var finish = steps.stream().mapToDouble(step -> step.finish).toArray();
    for (int i = 0; i < lanes.size(); i++) {
      int first = i;
      flight
          .ends()
          .add(
              lanes
                  .get(i)
                  .submit(
                      () -> {
                        for (int k = first; k < networks; k += lanes.size()) {
                          updates.get(k).step(batches.get(k), finish[k], time, scale, cooling);
                        }
                      }));
    }
  }

  private void finish() {
    var failures = new Failures();
    while (!flights.isEmpty()) failures.run(flights.remove()::finish);
    failures.check();
  }

  @Override
  public void close() {
    var failures = new Failures();
    failures.run(this::finish);
    for (var lane : lanes) failures.run(lane::close);
    failures.check();
  }
}
