package com.epsilon.reviewer.model;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.policy.Evaluation;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.reviewer.document.ModelInfo;
import com.epsilon.reviewer.review.ReviewModel;

/** 開いたモデルの貸し出し。評価は、モデルごとの公平なロックで 1 つずつ行う。閉じると、モデルをレジストリに返す。 */
public final class ModelLease implements ReviewModel, AutoCloseable {
  private final ModelRegistry registry;
  private final OpenModel model;
  private boolean closed;

  ModelLease(ModelRegistry registry, OpenModel model) {
    this.registry = registry;
    this.model = model;
  }

  public ModelInfo info() {
    return model.entry().info();
  }

  /** モデルが学んだ最終順位の報酬。モデルが報酬を示していなければ null。 */
  public RankReward reward() {
    return model.entry().reward();
  }

  @Override
  public boolean valued() {
    return model.entry().valued();
  }

  /**
   * 表示の確率を作る温度。models.json で上書きしていればその値を、無ければ方策の温度を返す。
   *
   * @throws IllegalStateException 上書きが無く、方策も温度を持たないとき（価値を出さない系列では呼ばない）
   */
  @Override
  public double temperature() {
    Double written = model.entry().temperature();
    if (written != null) return written;
    return model
        .temperature()
        .orElseThrow(
            () ->
                new IllegalStateException(
                    "Model " + model.entry().key().modelId() + " has no display temperature."));
  }

  @Override
  public Variant variant() {
    return model.entry().variant();
  }

  @Override
  public Evaluation evaluate(Observation observation) {
    return model.evaluate(observation);
  }

  @Override
  public void close() {
    if (closed) return;
    closed = true;
    registry.release(model);
  }
}
