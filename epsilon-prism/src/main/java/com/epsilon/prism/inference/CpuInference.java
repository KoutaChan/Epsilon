package com.epsilon.prism.inference;

import ai.djl.engine.InferenceMode;
import ai.djl.ndarray.NDManager;
import com.epsilon.agent.policy.BatchCompletion;
import com.epsilon.agent.runtime.DecisionInferenceIngress;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.base.torch.Torch;
import com.epsilon.prism.model.NetworkInputs;
import com.epsilon.prism.model.PrismNetwork;
import com.epsilon.prism.model.Staging;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.nio.file.Path;
import java.util.concurrent.CompletableFuture;

/**
 * CPU で計算する。要求はコアの数まで同時に受け取り、要求ごとに 1 つのスレッドで計算する。並べたネットワークは、空いているコアがあれば同時に
 * 計算する。
 */
final class CpuInference implements Inference {

  private final NDManager manager;
  private final PrismNetwork network;
  private final Precision precision;
  private final EncodingPool encodings;

  /** あと何個の要求を受け取れるか。 */
  private int free = CoreShare.CORES;

  private boolean closing;

  /** 次に要求を受け取れるようになると完了する。 */
  private CompletableFuture<Void> available = new CompletableFuture<>();

  private CpuInference(NDManager manager, PrismNetwork network, Precision precision) {
    this.manager = manager;
    this.network = network;
    this.precision = precision;
    encodings =
        new EncodingPool(network.header().format(), EagerDevice.TOKENS, ByteBuffer::allocateDirect);
  }

  /** 保存したモデルを読む。 */
  static CpuInference open(Path model, Precision precision) throws IOException {
    NDManager manager = Torch.cpu();
    try {
      return new CpuInference(manager, PrismNetwork.load(model, manager), precision);
    } catch (IOException | RuntimeException | Error failure) {
      manager.close();
      throw failure;
    }
  }

  @Override
  public synchronized DecisionInferenceIngress.Attempt tryAcquire() {
    if (closing) throw new IllegalStateException("CPU inference is closed");
    if (free == 0) return DecisionInferenceIngress.Attempt.blocked(available);
    free--;
    return DecisionInferenceIngress.Attempt.acquired(
        new DecisionInferenceIngress(this, null, this::release));
  }

  @Override
  public synchronized boolean needsWork() {
    return !closing && free > 0;
  }

  private void release() {
    CompletableFuture<Void> waiting;
    synchronized (this) {
      free++;
      waiting = available;
      available = new CompletableFuture<>();
      notifyAll();
    }
    waiting.complete(null);
  }

  @Override
  public BatchCompletion answer(Request request, DecisionInferenceIngress ingress) {
    ingress.handoff(this).move();
    try {
      var work = CompletableFuture.runAsync(() -> compute(request), CoreShare.THREADS);
      return new BatchCompletion(work.whenComplete((done, failure) -> release()));
    } catch (RuntimeException | Error rejected) {
      release();
      throw rejected;
    }
  }

  private void compute(Request request) {
    Encoding encoding = encodings.borrow();
    try {
      encodings.encode(encoding, request);
      encoding.answer(FloatBuffer.wrap(scores(encoding)), network.networks());
    } finally {
      encodings.release(encoding);
    }
  }

  /** 並べたネットワークの価値。並びは {@link Encoding#answer} が読む順。 */
  private float[] scores(Encoding encoding) {
    float[] scores = new float[network.networks() * encoding.actions()];
    CoreShare.run(network.networks(), index -> score(encoding, index, scores));
    return scores;
  }

  /** 1 本のネットワークの価値を書く。 */
  private void score(Encoding encoding, int index, float[] scores) {
    try (InferenceMode ignored = manager.getEngine().newInferenceMode()) {
      int first = 0;
      for (Encoding.Part part : encoding.parts()) {
        try (NDManager scope = manager.newSubManager()) {
          var staging = new Staging();
          var inputs = NetworkInputs.stage(scope, part.batch(), staging);
          staging.send(scope);
          float[] values = network.scores(inputs, index, precision).toFloatArray();
          System.arraycopy(values, 0, scores, first + index * values.length, values.length);
          first += network.networks() * values.length;
        }
      }
    }
  }

  @Override
  public void close() {
    CompletableFuture<Void> waiting;
    synchronized (this) {
      closing = true;
      waiting = available;
    }
    waiting.complete(null);
    synchronized (this) {
      boolean interrupted = false;
      while (free < CoreShare.CORES) {
        try {
          wait();
        } catch (InterruptedException ignored) {
          interrupted = true;
        }
      }
      if (interrupted) Thread.currentThread().interrupt();
    }
    manager.close();
  }
}
