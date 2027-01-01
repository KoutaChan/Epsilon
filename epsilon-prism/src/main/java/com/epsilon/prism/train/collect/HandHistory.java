package com.epsilon.prism.train.collect;

import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.train.compare.Finish;

/** 1 局の判断と結果。ここから分かれた枝が参照し終えるまで残す。 */
final class HandHistory {
  final LongIntMap moves = new LongIntMap();
  final LongIntMap known = new LongIntMap();
  final Trail trail;
  final TablePrint.History prints;
  final ReadyTrail ready;
  private final Finish finish;
  double[] ranks;
  double[][] endings;
  int[] kinds;
  int left;
  int count;
  int users;

  HandHistory(Variant variant) {
    trail = new Trail(variant.seats());
    prints = new TablePrint.History(variant);
    ready = new ReadyTrail(variant);
    finish = Finish.of(variant);
  }

  void clear() {
    moves.clear();
    known.clear();
    trail.clear();
    prints.clear();
    ready.clear();
    ranks = null;
    endings = null;
    kinds = null;
  }

  void complete(Engine engine, int count, double[] ranks, Ending ending, boolean hasSites) {
    this.count = count;
    this.ranks = ranks;
    int seats = engine.view(0).variant().seats();
    kinds = new int[seats];
    for (int s = 0; s < seats; s++) kinds[s] = finish.kind(engine, s);
    left = engine.view(0).liveLeft();
    if (!hasSites) return;
    prints.complete(engine);
    endings = new double[seats][];
    for (int s = 0; s < seats; s++) endings[s] = ending.read(engine, s);
  }

  /** 合流した時は判断の番号をずらし、元の経路の後半を引き継ぐ。 */
  void rejoin(HandHistory guide, int at, int shift, boolean hasSites) {
    if (hasSites) {
      prints.append(guide.prints, at, shift);
      guide.moves.each(moves::add);
      guide.known.each(known::add);
    }
    count = guide.count + shift;
    ranks = guide.ranks;
    endings = guide.endings;
    ready.append(guide.ready, at, shift);
    kinds = guide.kinds;
    left = guide.left;
  }
}
