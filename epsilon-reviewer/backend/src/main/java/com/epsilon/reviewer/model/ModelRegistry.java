package com.epsilon.reviewer.model;

import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * モデルのバージョンごとに方策を 1 つだけ開き、解析ともしもで共有する。貸し出していないモデルは、開いた数が上限を超えたら使っていない順に、上限の中でも
 * しばらく使わなければ閉じる。
 */
public final class ModelRegistry implements AutoCloseable {
  /** 使われないモデルを閉じるまでの時間。 */
  private static final Duration IDLE = Duration.ofMinutes(10);

  private final ModelCatalog catalog;
  private final int maxOpen;
  private final Map<ModelKey, OpenModel> open = new HashMap<>();
  private boolean closed;

  public ModelRegistry(ModelCatalog catalog, int maxOpen) {
    this.catalog = catalog;
    this.maxOpen = maxOpen;
  }

  public ModelCatalog catalog() {
    return catalog;
  }

  /**
   * モデルを借りる。開いていなければ開く。
   *
   * @return 使い終わったら閉じる
   * @throws ReviewerException model_unavailable・shutting_down
   */
  public ModelLease acquire(ModelKey key) {
    OpenModel model;
    synchronized (this) {
      if (closed) throw new ReviewerException(ErrorCode.SHUTTING_DOWN);
      model = open.computeIfAbsent(key, missing -> new OpenModel(catalog.usable(missing)));
      model.leases++;
    }
    try {
      model.open();
    } catch (RuntimeException failure) {
      synchronized (this) {
        model.leases--;
        if (model.failed()) open.remove(key, model);
      }
      throw failure;
    }
    closeIdle(Long.MAX_VALUE);
    return new ModelLease(this, model);
  }

  void release(OpenModel model) {
    synchronized (this) {
      model.leases--;
      model.lastUsed = System.nanoTime();
    }
    closeIdle(Long.MAX_VALUE);
  }

  /** しばらく使われていないモデルを閉じる。 */
  public void sweep() {
    closeIdle(IDLE.toNanos());
  }

  /** 貸し出していないモデルを使っていない順に見て、上限を超えた分と、{@code nanos} より長く使っていないものを閉じる。 */
  void closeIdle(long nanos) {
    List<OpenModel> closing = new ArrayList<>();
    synchronized (this) {
      long now = System.nanoTime();
      List<OpenModel> idle =
          open.values().stream()
              .filter(model -> model.leases == 0)
              .sorted(Comparator.comparingLong(model -> model.lastUsed - now))
              .toList();
      for (OpenModel model : idle)
        if (open.size() > maxOpen || now - model.lastUsed > nanos) {
          open.remove(model.registered.key());
          closing.add(model);
        }
    }
    closing.forEach(OpenModel::close);
  }

  @Override
  public void close() {
    List<OpenModel> closing;
    synchronized (this) {
      closed = true;
      closing = List.copyOf(open.values());
      open.clear();
    }
    closing.forEach(OpenModel::close);
  }
}
