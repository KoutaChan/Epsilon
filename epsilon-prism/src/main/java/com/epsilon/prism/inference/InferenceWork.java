package com.epsilon.prism.inference;

import ai.djl.pytorch.engine.PtStream;
import com.epsilon.agent.runtime.DecisionDevicePipeline.Slot;
import com.epsilon.agent.runtime.DecisionDevicePipeline.Work;
import java.nio.FloatBuffer;
import java.util.concurrent.CompletableFuture;

/** スロットで進める、1 つの要求の計算。計算の終わりを待つ所と、答えを書く所と、失敗を伝える所をまとめる。 */
abstract class InferenceWork implements Work {

  private final Encoding encoding;
  private final int networks;
  private final CompletableFuture<Void> result;
  private boolean submitted;
  private boolean recorded;
  private Throwable failure;

  /** @param networks 並べたネットワークの数 */
  InferenceWork(Encoding encoding, int networks, CompletableFuture<Void> result) {
    this.encoding = encoding;
    this.networks = networks;
    this.result = result;
  }

  /** 計算を出すストリーム。 */
  abstract PtStream stream(Slot slot);

  /** {@link #stream} のストリームに、計算を出す。 */
  abstract void compute(Slot slot);

  /** ホストに届いた価値。並びは {@link Encoding#answer} が読む順。計算が終わった後に読む。 */
  abstract FloatBuffer scores(Slot slot);

  @Override
  public final long estimatedWorkUnits() {
    return encoding.rows();
  }

  @Override
  public final void submit(Slot slot) {
    submitted = true;
    try (var scope = stream(slot).openScope()) {
      compute(slot);
      slot.computeReady().record();
      recorded = true;
    }
  }

  @Override
  public final boolean isComplete(Slot slot) {
    return slot.computeReady().isComplete();
  }

  @Override
  public final void complete(Slot slot) {
    encoding.answer(scores(slot), networks);
  }

  @Override
  public final boolean abort(Slot slot, Throwable problem) {
    fail(problem);
    try {
      settle(slot);
      release(slot);
      return true;
    } catch (Throwable unsettled) {
      problem.addSuppressed(unsettled);
      return false;
    }
  }

  /** GPU に出した計算が終わるまで待つ。終わったことを確かめられなければ、例外を投げる。 */
  private void settle(Slot slot) {
    if (!submitted) return;
    if (!recorded) {
      try (var scope = stream(slot).openScope()) {
        slot.computeReady().record();
      }
    }
    slot.computeReady().synchronize();
  }

  @Override
  public final void fail(Throwable problem) {
    if (failure == null) failure = problem;
    else if (failure != problem) failure.addSuppressed(problem);
  }

  @Override
  public final void publish() {
    if (failure == null) result.complete(null);
    else result.completeExceptionally(failure);
  }
}
