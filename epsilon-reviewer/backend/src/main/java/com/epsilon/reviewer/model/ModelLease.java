package com.epsilon.reviewer.model;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.policy.Evaluation;
import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.reviewer.document.ModelInfo;
import com.epsilon.reviewer.review.ReviewModel;
import java.util.concurrent.locks.ReadWriteLock;
import java.util.concurrent.locks.ReentrantReadWriteLock;

/** 開いたモデルの貸し出し。閉じると、進んでいる評価が終わるのを待ってから返す。 */
public final class ModelLease implements ReviewModel, AutoCloseable {
  private final ModelRegistry registry;
  private final OpenModel model;

  /** 評価の間は読み取り側を、返すときは書き込み側を取る。返した後のモデルは、いつ閉じられるか分からない。 */
  private final ReadWriteLock use = new ReentrantReadWriteLock();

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
  public Double temperature() {
    return model.temperature();
  }

  /** @throws IllegalStateException 返した後に頼んだ */
  @Override
  public Evaluation evaluate(Observation observation) {
    use.readLock().lock();
    try {
      if (returned) throw new IllegalStateException("The model has been returned.");
      return model.evaluate(observation);
    } finally {
      use.readLock().unlock();
    }
  }

  @Override
  public void close() {
    use.writeLock().lock();
    try {
      if (returned) return;
      returned = true;
    } finally {
      use.writeLock().unlock();
    }
    registry.release(model);
  }
}
