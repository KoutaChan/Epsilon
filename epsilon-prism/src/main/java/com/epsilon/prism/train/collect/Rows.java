package com.epsilon.prism.train.collect;

import java.util.ArrayList;
import java.util.BitSet;
import java.util.List;

/** 同じ方策で次に決める手を並べる。表現が要る判断だけを学習席として頼む。 */
final class Rows {
  final Answers answers;
  private final List<long[]> words = new ArrayList<>();
  private final BitSet learners = new BitSet();
  private Inference network;
  private Projection projection;
  private boolean mixed;
  private int next;

  Rows(Answers answers) {
    this.answers = answers;
  }

  void clear() {
    if (next != words.size())
      throw new IllegalStateException("Read " + next + " of " + words.size() + " answers");
    words.clear();
    learners.clear();
    projection = null;
    mixed = false;
    next = 0;
  }

  int size() {
    return words.size();
  }

  int next() {
    return next++;
  }

  long[] get(int row) {
    return words.get(row);
  }

  void add(long[] row, Inference network, Worth worth) {
    this.network = network;
    if (worth != null) {
      learners.set(words.size());
      mixed |= projection != null && projection != worth.projection;
      projection = worth.projection;
    }
    words.add(row);
  }

  void infer() throws Exception {
    if (words.isEmpty()) return;
    var detailed = new boolean[words.size()];
    for (int i = learners.nextSetBit(0); i >= 0; i = learners.nextSetBit(i + 1)) detailed[i] = true;
    // 同じ方策でも、見積もりの更新直後は違う射影が同居しうる。
    network.infer(words.toArray(long[][]::new), detailed, mixed ? null : projection, answers);
  }
}
