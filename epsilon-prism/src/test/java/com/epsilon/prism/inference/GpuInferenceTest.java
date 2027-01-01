package com.epsilon.prism.inference;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import com.epsilon.agent.runtime.InferenceDispatcher;
import com.epsilon.agent.runtime.NetworkRuntime;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.Resources;
import com.epsilon.prism.inference.PolicyCheckpoint.AgariMode;
import com.epsilon.prism.model.SmallModel;
import java.nio.ByteBuffer;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.IntFunction;
import org.testng.annotations.Test;

public class GpuInferenceTest {

  private static final SmallModel MODEL = new SmallModel(Variant.TENHOU_4P, SmallModel.V2);

  private static Request request() {
    var rows = MODEL.decisions();
    return new Request(rows, new int[rows.size()], null, AgariMode.LEGACY);
  }

  private static EncodingPool pool(IntFunction<ByteBuffer> memory) {
    return new EncodingPool(MODEL.header().format(), 4096, memory);
  }

  @Test(timeOut = 30_000)
  public void aCallbackOfFailedEncodingMayCloseTheInference() throws Exception {
    var pool =
        pool(
            bytes -> {
              throw new IllegalStateException("No memory");
            });
    try (var owned = new Resources();
        var uses = new Resources()) {
      var runtime = owned.add(new NetworkRuntime(1, 1, 1));
      var registration = uses.add(runtime.dispatcher().register(List.of(new Backend())));
      var inference = new GpuInference(runtime, pool, registration, owned, uses);
      var callback = new CountDownLatch(1);
      // 符号化のスレッドで失敗させるために、通知を登録し終えるまで、そのスレッドをふさぐ。
      runtime.encodeRows(1, (from, to) -> awaitUninterruptibly(callback));
      var closed =
          inference
              .answer(request(), inference.tryAcquire().ingress())
              .handle(
                  (answered, failure) -> {
                    inference.close();
                    return failure;
                  });
      callback.countDown();
      var failure = closed.get(10, TimeUnit.SECONDS);
      assertEquals(failure.getCause().getMessage(), "No memory");
      expectThrows(IllegalStateException.class, inference::tryAcquire);
    }
  }

  private static void awaitUninterruptibly(CountDownLatch latch) {
    try {
      latch.await();
    } catch (InterruptedException interrupted) {
      throw new IllegalStateException(interrupted);
    }
  }

  @Test
  public void theModelStaysOpenWhenTheDeviceMayStillUseIt() {
    var released = new AtomicBoolean();
    try (var runtime = new NetworkRuntime(1, 1, 1)) {
      var owned = new Resources();
      var uses = new Resources();
      owned.add(() -> released.set(true));
      AutoCloseable lease =
          () -> {
            throw new IllegalStateException("Quarantined");
          };
      uses.add(lease);
      var registration = uses.add(runtime.dispatcher().register(List.of(new Backend())));
      var pool = pool(ByteBuffer::allocateDirect);
      var inference = new GpuInference(runtime, pool, registration, owned, uses);
      var failure = expectThrows(IllegalStateException.class, inference::close);
      assertEquals(failure.getMessage(), "Quarantined");
      assertFalse(released.get());
    }
  }

  @Test(timeOut = 30_000)
  public void cancellationCannotSkipReturningTheInputOrReservation() throws Exception {
    var request = request();
    var backend = new Backend();
    try (var owned = new Resources();
        var uses = new Resources()) {
      var runtime = owned.add(new NetworkRuntime(1, 1, 1));
      var registration = uses.add(runtime.dispatcher().register(List.of(backend)));
      var pool = pool(ByteBuffer::allocateDirect);
      var inference = new GpuInference(runtime, pool, registration, owned, uses);
      Encoding last = null;
      boolean failed = false;
      for (boolean fail : new boolean[] {false, false, true, false}) {
        var submitted = backend.next();
        var done = inference.answer(request, inference.tryAcquire().ingress());
        try {
          Encoding input = submitted.get(5, TimeUnit.SECONDS);
          // 失敗した計算の入力だけは、使い回さない。
          if (last != null) assertEquals(input == last, !failed);
          last = input;
          assertFalse(done.cancel(true));
          assertFalse(done.isDone());
          assertFalse(inference.tryAcquire().acquired());
        } finally {
          if (fail) backend.result.completeExceptionally(new IllegalStateException());
          else backend.result.complete(null);
        }
        if (fail) expectThrows(CompletionException.class, done::join);
        else done.get(5, TimeUnit.SECONDS);
        assertTrue(done.isDone());
        failed = fail;
      }
      inference.close();
      assertFalse(inference.needsWork());
      expectThrows(IllegalStateException.class, inference::tryAcquire);
    }
  }

  /** 受付から入力を受け取り、試験が計算の完了を知らせるまで待つ。 */
  private static final class Backend
      implements InferenceDispatcher.Device, InferenceDispatcher.Backend<Encoding, Void> {
    private CompletableFuture<Encoding> submitted;
    private CompletableFuture<Void> result;

    CompletableFuture<Encoding> next() {
      result = new CompletableFuture<>();
      submitted = new CompletableFuture<>();
      return submitted;
    }

    @Override
    public CompletableFuture<Void> trySubmit(Encoding input, Runnable handoff) {
      submitted.complete(input);
      return result;
    }

    @Override
    public InferenceDispatcher.Device device() {
      return this;
    }

    @Override
    public Object key() {
      return this;
    }

    @Override
    public int slots() {
      return 1;
    }

    @Override
    public int hostCapacity() {
      return 1;
    }

    @Override
    public int suppliedBatches() {
      return 0;
    }

    @Override
    public long pendingWork() {
      return 0;
    }

    @Override
    public CompletableFuture<Void> capacityAvailable() {
      return new CompletableFuture<>();
    }
  }
}
