package com.epsilon.prism.inference;

import ai.djl.Device;
import com.epsilon.agent.policy.BatchCompletion;
import com.epsilon.agent.policy.PolicyOptions;
import com.epsilon.agent.runtime.DecisionDevicePipeline;
import com.epsilon.agent.runtime.DecisionDevicePipeline.HostReadyCell;
import com.epsilon.agent.runtime.DecisionInferenceIngress;
import com.epsilon.agent.runtime.InferenceDispatcher;
import com.epsilon.agent.runtime.InferenceDispatcher.Registration;
import com.epsilon.agent.runtime.InferenceDispatcher.Reservation;
import com.epsilon.agent.runtime.NetworkRuntime;
import com.epsilon.prism.Resources;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.CompletableFuture;

/** GPU で計算する。入力はランタイムの符号化のスレッドで書き、計算はほかのモデルと共有するパイプラインに出す。 */
final class GpuInference implements Inference {

  /** 予約の中身。 */
  private record Route(Reservation<Encoding, Void> reservation) {}

  private final NetworkRuntime runtime;
  private final EncodingPool encodings;
  private final Registration<Encoding, Void> registration;

  /** 開いた順に、自分で作ったランタイムと、モデル。 */
  private final Resources owned;

  /** 開いた順に、パイプラインを使う権利と、受付への登録。 */
  private final Resources uses;

  private boolean closing;

  GpuInference(
      NetworkRuntime runtime,
      EncodingPool encodings,
      Registration<Encoding, Void> registration,
      Resources owned,
      Resources uses) {
    this.runtime = runtime;
    this.encodings = encodings;
    this.registration = registration;
    this.owned = owned;
    this.uses = uses;
  }

  /**
   * 保存したモデルを GPU に読み、受付に登録する。
   *
   * @param shared 呼び出し側のランタイム。null なら、1 つの要求ずつ計算するランタイムを自分で持つ
   */
  static GpuInference open(Path model, Device device, PolicyOptions options, NetworkRuntime shared)
      throws IOException {
    var owned = new Resources();
    var uses = new Resources();
    try {
      NetworkRuntime runtime = shared != null ? shared : owned.add(new NetworkRuntime(1, 1, 1));
      DeviceInference inference =
          owned.add(
              switch (options.kernels()) {
                case EAGER -> EagerDevice.open(model, device, options.precision(), runtime.slots());
                case NATIVE ->
                    KernelDevice.open(
                        model, device, options.precision(), options.maxBatch(), runtime.slots());
              });
      var lease = uses.add(runtime.lease(device));
      var registration =
          uses.add(runtime.dispatcher().register(List.of(new Backend(lease, inference))));
      return new GpuInference(runtime, inference.encodings(), registration, owned, uses);
    } catch (IOException | RuntimeException | Error failure) {
      uses.closeAfter(failure);
      owned.closeAfter(failure);
      throw failure;
    }
  }

  @Override
  public synchronized DecisionInferenceIngress.Attempt tryAcquire() {
    if (closing) throw new IllegalStateException("GPU inference is closed");
    var attempt = registration.tryReserve();
    if (!attempt.acquired()) return DecisionInferenceIngress.Attempt.blocked(attempt.available());
    var reservation = attempt.reservation();
    return DecisionInferenceIngress.Attempt.acquired(
        new DecisionInferenceIngress(this, new Route(reservation), reservation::close));
  }

  @Override
  public synchronized boolean needsWork() {
    return !closing && registration.needsWork();
  }

  @Override
  public BatchCompletion answer(Request request, DecisionInferenceIngress ingress) {
    var reservation = ((Route) ingress.handoff(this).move()).reservation();
    Encoding encoding = encodings.borrow();
    CompletableFuture.completedFuture(request)
        .thenCompose(accepted -> encodings.encode(encoding, accepted, runtime))
        .whenComplete(
            (encoded, failure) -> {
              if (failure == null) {
                reservation.submit(encoding);
              } else {
                encodings.release(encoding);
                reservation.fail(failure);
              }
            });
    return new BatchCompletion(
        reservation
            .result()
            .whenComplete(
                (answered, failure) -> {
                  // 計算に失敗したら、GPU がまだ読んでいるかもしれないので、入力を使い回さない。
                  if (failure == null) encodings.release(encoding);
                }));
  }

  @Override
  public void close() {
    synchronized (this) {
      if (closing) return;
      closing = true;
    }
    // GPU が使い終えたと確かめられなければ、ここで例外になる。まだ読み書きされているかもしれないので、モデルと入出力は解放しない。
    uses.close();
    owned.close();
  }

  /** 符号化を終えた要求を、GPU のパイプラインに積む。 */
  private record Backend(DecisionDevicePipeline.Lease lease, DeviceInference inference)
      implements InferenceDispatcher.Backend<Encoding, Void> {

    @Override
    public InferenceDispatcher.Device device() {
      return lease.inferenceDevice();
    }

    @Override
    public CompletableFuture<Void> trySubmit(Encoding encoding, Runnable slotHandoff) {
      HostReadyCell cell = lease.acquireHostReadyCell();
      if (cell == null) return null;
      var result = new CompletableFuture<Void>();
      try {
        cell.onSlotHandoff(slotHandoff);
        var work = inference.work(encoding, result);
        lease.claim(cell);
        lease.submitClaimed(work, cell);
      } catch (RuntimeException | Error failure) {
        cell.abortIfActive();
        result.completeExceptionally(failure);
      }
      return result;
    }
  }
}
