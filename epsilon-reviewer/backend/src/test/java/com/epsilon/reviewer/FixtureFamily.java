package com.epsilon.reviewer;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.policy.Evaluation;
import com.epsilon.agent.policy.InlinePolicy;
import com.epsilon.agent.policy.ModelFamily;
import com.epsilon.agent.policy.Policy;
import com.epsilon.agent.policy.PolicyOptions;
import com.epsilon.agent.policy.Series;
import com.epsilon.agent.runtime.NetworkRuntime;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.mahjong.rules.Variant;
import java.nio.file.Path;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;

/** チェックポイントの重みを読まないテスト用の系列。手の価値は行動の番号の −0.001 倍なので、番号の最も小さい手を選ぶ。 */
public final class FixtureFamily implements ModelFamily {
  public static final double TEMPERATURE = 0.002;

  /** 開いている方策の数。 */
  public final AtomicInteger open = new AtomicInteger();

  /** チェックポイントのフォルダーの名前ごとの、モデルが学んだ報酬。 */
  public final Map<String, RankReward> rewards = new ConcurrentHashMap<>();

  /** 方策を開く前に呼ぶ。 */
  public volatile Runnable opening = () -> {};

  /** 判断を評価する前に呼ぶ。 */
  public volatile Runnable evaluating = () -> {};

  private final Series series;

  /** @param series 名乗る系列。PRISM なら手の価値も返す */
  public FixtureFamily(Series series) {
    this.series = series;
  }

  @Override
  public Series series() {
    return series;
  }

  @Override
  public Optional<RankReward> reward(Path checkpoint) {
    return Optional.ofNullable(rewards.get(checkpoint.getFileName().toString()));
  }

  @Override
  public Policy open(
      Path checkpoint, Variant variant, PolicyOptions options, NetworkRuntime runtime) {
    opening.run();
    open.incrementAndGet();
    return new InlinePolicy() {
      @Override
      public Variant variant() {
        return variant;
      }

      @Override
      public String label() {
        return "fixture";
      }

      @Override
      public int act(Observation observation) {
        return evaluate(observation).greedy();
      }

      @Override
      public Evaluation evaluate(Observation observation) {
        evaluating.run();
        return evaluation(observation, series == Series.PRISM);
      }

      @Override
      public OptionalDouble temperature() {
        return OptionalDouble.of(TEMPERATURE);
      }

      @Override
      public void close() {
        open.decrementAndGet();
      }
    };
  }

  private static Evaluation evaluation(Observation observation, boolean valued) {
    int count = observation.legalActions();
    float[] values = new float[count];
    int greedy = 0;
    for (int i = 0; i < count; i++) {
      values[i] = -0.001f * observation.action(i).code();
      if (values[i] > values[greedy]) greedy = i;
    }
    float[] probabilities = new float[count];
    double sum = 0;
    for (float value : values) sum += Math.exp((value - values[greedy]) / TEMPERATURE);
    for (int i = 0; i < count; i++)
      probabilities[i] = (float) (Math.exp((values[i] - values[greedy]) / TEMPERATURE) / sum);
    return new Evaluation(probabilities, valued ? values : null, greedy);
  }
}
