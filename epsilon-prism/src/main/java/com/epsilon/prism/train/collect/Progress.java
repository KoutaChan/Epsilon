package com.epsilon.prism.train.collect;

import com.epsilon.grp.train.GameRecord;
import com.epsilon.prism.train.rank.FinalRanks;
import java.util.ArrayList;
import java.util.List;

/** 同じネットワークを使う対局と、書き出す側が共有する状態。 */
final class Progress {
  final Sampler sampler;
  final double[] utilities;
  volatile FinalRanks outlook = FinalRanks::standing;
  volatile LateSelection late;
  volatile boolean paused;
  volatile boolean stopped;
  private Policy current;
  private List<Collected> comparisons = new ArrayList<>();
  private List<GameRecord> games = new ArrayList<>();

  Progress(Sampler sampler, double[] utilities) {
    this.sampler = sampler;
    this.utilities = utilities;
  }

  synchronized void publish(Policy policy) {
    current = policy;
  }

  /** 方策の取得と使用数の加算の間には、次の方策を公開させない。 */
  synchronized Policy enter() {
    return current.retain();
  }

  synchronized void add(Collected result) {
    comparisons.add(result);
  }

  synchronized void add(GameRecord game) {
    games.add(game);
  }

  synchronized int size() {
    return comparisons.size();
  }

  synchronized List<Collected> drain() {
    var done = comparisons;
    comparisons = new ArrayList<>();
    return done;
  }

  synchronized List<GameRecord> finished() {
    if (games.isEmpty()) return List.of();
    var done = games;
    games = new ArrayList<>();
    return done;
  }
}
