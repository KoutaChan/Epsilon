package com.epsilon.reviewer.review;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.policy.Evaluation;
import com.epsilon.mahjong.rules.Variant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/** 渡された O を覚えておくテスト用のモデル。手の価値は O の中身だけで決めるので、同じ O には同じ評価を返す。 */
public final class InputRecorder implements ReviewModel {
  /** 渡された O の中身（呼ばれた順）。 */
  public final List<long[]> inputs = Collections.synchronizedList(new ArrayList<>());

  private final Variant variant;

  public InputRecorder(Variant variant) {
    this.variant = variant;
  }

  /** 最後に渡された O。 */
  public Observation last() {
    return new Observation(variant).bind(inputs.getLast(), 0);
  }

  @Override
  public Evaluation evaluate(Observation observation) {
    var copy = new ObservationBatch(variant, observation.longs());
    copy.add(observation);
    long[] input = Arrays.copyOf(copy.words(), copy.longs(0));
    inputs.add(input);
    int count = observation.legalActions();
    float[] values = new float[count];
    for (int i = 0; i < count; i++)
      values[i] = Math.floorMod(31 * Arrays.hashCode(input) + observation.action(i).code(), 997);
    float[] probabilities = new float[count];
    Arrays.fill(probabilities, 1f / count);
    return new Evaluation(probabilities, values, 0);
  }

  @Override
  public Variant variant() {
    return variant;
  }

  @Override
  public Double temperature() {
    return 1.0;
  }
}
