package com.epsilon.reviewer.analysis;

import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Presence;
import com.epsilon.agent.settings.Range;

/**
 * 解析ジョブの設定。終わっていないジョブはオーナーごとに 1 つまで。
 *
 * @param workers 同時に進める解析の数
 * @param evaluators 判断を評価するスレッドの数。進んでいる全ての解析で分け合う。null なら {@link #evaluationThreads} が決める
 * @param queue 実行を待たせておけるジョブの数
 * @param keepHours 終わったジョブを覚えておく時間（時間）
 */
public record AnalysisSettings(
    @Key(doc = "同時に進める解析の数", value = "4") @Range(min = 1) int workers,
    @Key(doc = "判断を評価するスレッドの数。全ての解析で分け合う（無ければ論理プロセッサーの数の半分で、多くても 8）", presence = Presence.ABSENT)
        @Range(min = 1)
        Integer evaluators,
    @Key(doc = "実行を待たせておけるジョブの数", value = "16") @Range(min = 1) int queue,
    @Key(doc = "終わったジョブを覚えておく時間（時間）", value = "24") @Range(min = 1) int keepHours) {

  /** 設定に無いときの、評価のスレッドの数の上限。CPU の推論は、これより増やしても速くならず、使うメモリだけが増える。 */
  private static final int MAX_DEFAULT_EVALUATORS = 8;

  /** 判断を評価するスレッドの数。設定に無ければ、論理プロセッサーの数の半分で、多くても {@link #MAX_DEFAULT_EVALUATORS}。 */
  int evaluationThreads() {
    return evaluators != null
        ? evaluators
        : Math.clamp(Runtime.getRuntime().availableProcessors() / 2, 1, MAX_DEFAULT_EVALUATORS);
  }
}
