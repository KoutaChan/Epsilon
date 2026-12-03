package com.epsilon.prism.policy;

import ai.djl.Device;
import ai.djl.engine.Engine;
import ai.djl.pytorch.engine.PtEngine;
import ai.djl.pytorch.engine.PtEvent;
import ai.djl.pytorch.engine.PtStream;
import com.epsilon.prism.backend.KernelInputs;
import com.epsilon.prism.input.HostBatch;
import com.epsilon.prism.kernel.KernelProvider;
import com.epsilon.prism.kernel.KernelProvider.Plan;
import com.epsilon.prism.kernel.KernelProvider.Request;
import com.epsilon.prism.kernel.PackedWeights;
import java.nio.ByteBuffer;

/** 受付スロットからの提出と完了イベントを、プロバイダーに渡した計算ストリームに積む。 */
final class KernelLane implements NativeInference.Lane {
  private final PtStream stream;
  private final Plan plan;
  private final KernelInputs inputs;

  private KernelLane(PtStream stream, Plan plan, Request request) {
    this.stream = stream;
    this.plan = plan;
    inputs = new KernelInputs(request.model());
  }

  /**
   * レーンのストリームに計画を開き、重みを公開する。
   *
   * @throws IllegalStateException プロバイダーが計画を開けないとき（共有ライブラリが読めない、デバイスが合わないなど）。バックエンドと
   *     デバイスを付け、元の例外を原因に持つ
   */
  static KernelLane open(
      Device device, KernelProvider provider, Request request, PackedWeights weights) {
    PtEngine engine = (PtEngine) Engine.getEngine(PtEngine.ENGINE_NAME);
    PtStream stream = engine.newStream(device);
    try {
      Plan plan;
      try {
        plan = provider.open(request, stream.getId());
      } catch (RuntimeException | LinkageError e) {
        throw new IllegalStateException(
            "Cannot open the "
                + request.backend()
                + " collection plan on GPU "
                + request.device()
                + ": "
                + e.getMessage(),
            e);
      }
      try {
        plan.publish(weights);
        return new KernelLane(stream, plan, request);
      } catch (RuntimeException | Error e) {
        plan.close();
        throw e;
      }
    } catch (RuntimeException | Error e) {
      stream.close();
      throw e;
    }
  }

  @Override
  public void submit(HostBatch input, ByteBuffer out, long generation) {
    plan.submit(inputs.batch(input, out), generation);
  }

  @Override
  public void record(PtEvent event) {
    try (var ignored = stream.openScope()) {
      event.record();
    }
  }

  @Override
  public void synchronize() {
    try (var event = stream.newEvent()) {
      record(event);
      event.synchronize();
    }
  }

  @Override
  public void close() {
    try {
      plan.close();
    } finally {
      stream.close();
    }
  }
}
