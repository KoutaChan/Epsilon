package com.epsilon.prism.inference;

import ai.djl.Device;
import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.policy.BatchCompletion;
import com.epsilon.agent.policy.BatchedPolicy;
import com.epsilon.agent.policy.Evaluation;
import com.epsilon.agent.policy.PolicyOptions;
import com.epsilon.agent.policy.Series;
import com.epsilon.agent.runtime.DecisionInferenceIngress;
import com.epsilon.agent.runtime.Kernels;
import com.epsilon.agent.runtime.NetworkDevices;
import com.epsilon.agent.runtime.NetworkRuntime;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.inference.PolicyCheckpoint.AgariMode;
import com.epsilon.prism.model.KernelDeclaration;
import com.epsilon.prism.model.ModelHeader;
import java.io.IOException;
import java.nio.file.Path;
import java.util.OptionalDouble;

/** 保存したモデルで打つ方策。打つ手は手ごとの価値だけで決まり、評価の確率は価値の差を見せるために作る。 */
public final class PrismPolicy implements BatchedPolicy {

  /** 評価の確率を作る温度。単位は価値と同じ。 */
  private static final double TEMPERATURE = 0.002;

  private final Variant variant;
  private final String label;
  private final int maxBatch;
  private final AgariMode agariMode;
  private final Inference inference;

  private PrismPolicy(
      Variant variant, String label, int maxBatch, AgariMode agariMode, Inference inference) {
    this.variant = variant;
    this.label = label;
    this.maxBatch = maxBatch;
    this.agariMode = agariMode;
    this.inference = inference;
  }

  /**
   * 保存した方策を開く。
   *
   * @param checkpoint 方策のディレクトリ（{@link PolicyCheckpoint}）
   * @param runtime GPU の計算を載せるランタイム。null なら、GPU では自分のランタイムを持つ
   * @throws IOException モデルまたは方策の指定を読めないとき
   * @throws IllegalArgumentException 専用カーネルの無い組み合わせを指定したとき
   * @throws IllegalStateException モデルのルールが違うとき、または専用カーネルが使えないとき
   */
  public static PrismPolicy open(
      Path checkpoint, Variant variant, PolicyOptions options, NetworkRuntime runtime)
      throws IOException {
    var policy = new PolicyCheckpoint(checkpoint);
    Path model = policy.model();
    var header = ModelHeader.read(model);
    AgariMode agariMode = policy.readAgariMode(header.shape());
    Variant found = header.format().variant();
    if (found != variant) {
      throw new IllegalStateException(mismatch(variant, found) + " in " + checkpoint);
    }
    Device device = NetworkDevices.device(options.device());
    if (options.kernels() == Kernels.NATIVE) {
      KernelDeclaration.requireSupported(header);
      if (!device.isGpu()) {
        throw new IllegalArgumentException(
            "No NATIVE kernels for CPU inference; use EAGER kernels");
      }
    }
    Inference inference =
        device.isGpu()
            ? GpuInference.open(model, device, options, runtime)
            : CpuInference.open(model, options.precision());
    return new PrismPolicy(
        variant, Series.PRISM.label(checkpoint), options.maxBatch(), agariMode, inference);
  }

  private static String mismatch(Variant expected, Variant found) {
    return "Variant mismatch: expected " + expected + " but found " + found;
  }

  @Override
  public Variant variant() {
    return variant;
  }

  @Override
  public String label() {
    return label;
  }

  @Override
  public int admission(Observation observation) {
    return 0;
  }

  @Override
  public int maxBatch(int admission) {
    return maxBatch;
  }

  @Override
  public DecisionInferenceIngress.Attempt tryAcquire(int admission) {
    return inference.tryAcquire();
  }

  @Override
  public boolean needsWork() {
    return inference.needsWork();
  }

  @Override
  public BatchCompletion choose(
      ObservationBatch batch, int[] chosen, DecisionInferenceIngress reservation) {
    try {
      if (batch.variant() != variant) {
        throw new IllegalArgumentException(mismatch(variant, batch.variant()));
      }
      if (batch.size() < 1 || batch.size() > maxBatch) {
        throw new IllegalArgumentException(
            "Expected 1 to " + maxBatch + " observations, got " + batch.size());
      }
      if (chosen.length < batch.size()) {
        throw new IllegalArgumentException("Too few output slots for " + batch.size() + " rows");
      }
    } catch (RuntimeException failure) {
      reservation.abort();
      throw failure;
    }
    return inference.answer(new Request(batch, chosen, null, agariMode), reservation);
  }

  /** 判断を評価する。合法手が 1 つなら、計算せずに価値を 0 とする。 */
  @Override
  public Evaluation evaluate(Observation observation) {
    if (observation.variant() != variant) {
      throw new IllegalArgumentException(mismatch(variant, observation.variant()));
    }
    if (observation.legalActions() == 1) {
      return new Evaluation(new float[] {1}, new float[] {0}, 0);
    }
    var decision = new ObservationBatch(variant, observation.longs());
    decision.add(observation);
    int[] chosen = new int[1];
    float[][] values = new float[1][];
    inference.answer(new Request(decision, chosen, values, agariMode), acquire()).join();
    return new Evaluation(softmax(values[0]), values[0], chosen[0]);
  }

  /** 容量が空くまで待って予約する。 */
  private DecisionInferenceIngress acquire() {
    var attempt = inference.tryAcquire();
    while (!attempt.acquired()) {
      attempt.available().join();
      attempt = inference.tryAcquire();
    }
    return attempt.ingress();
  }

  private static float[] softmax(float[] values) {
    double greatest = Double.NEGATIVE_INFINITY;
    for (float value : values) greatest = Math.max(greatest, value);
    double[] weights = new double[values.length];
    double total = 0;
    for (int action = 0; action < values.length; action++) {
      weights[action] = Math.exp((values[action] - greatest) / TEMPERATURE);
      total += weights[action];
    }
    float[] probabilities = new float[values.length];
    for (int action = 0; action < values.length; action++) {
      probabilities[action] = (float) (weights[action] / total);
    }
    return probabilities;
  }

  @Override
  public OptionalDouble temperature() {
    return OptionalDouble.of(TEMPERATURE);
  }

  @Override
  public void close() {
    inference.close();
  }
}
