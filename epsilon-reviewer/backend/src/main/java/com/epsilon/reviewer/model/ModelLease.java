package com.epsilon.reviewer.model;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.policy.Evaluation;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.reviewer.document.ModelInfo;
import com.epsilon.reviewer.review.ReviewModel;

/** 開いたモデルの貸し出し。閉じると返す。 */
public final class ModelLease implements ReviewModel, AutoCloseable {
  private final ModelRegistry registry;
  private final OpenModel model;
  private boolean returned;

  ModelLease(ModelRegistry registry, OpenModel model) {
    this.registry = registry;
    this.model = model;
  }

  public ModelInfo info() {
    return model.registered.declared().info();
  }

  /** モデルが学んだ最終順位の報酬。分からなければ null。 */
  public RankReward reward() {
    return model.registered.reward();
  }

  @Override
  public Variant variant() {
    return model.registered.declared().variant();
  }

  @Override
  public boolean valued() {
    return model.registered.declared().valued();
  }

  @Override
  public double temperature() {
    return model.temperature();
  }

  @Override
  public Evaluation evaluate(Observation observation) {
    return model.evaluate(observation);
  }

  @Override
  public void close() {
    if (returned) return;
    returned = true;
    registry.release(model);
  }
}
