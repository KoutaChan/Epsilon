package com.epsilon.prism.train.collect;

import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.train.compare.Finish;
import java.util.Arrays;

/** 1つの局で席ごとに聴牌していた時点を記録する。 */
final class ReadyTrail {
  private static final int BITS = 7;

  /** 席ごとの記録。上の桁から、それまでの判断の数、残り牌7ビット。 */
  private final int[][] marks;

  private final int[] sizes;
  private final int[] rivers;

  ReadyTrail(Variant variant) {
    marks = new int[variant.seats()][variant.maxDrawsPerSeat()];
    sizes = new int[variant.seats()];
    rivers = new int[variant.seats()];
    clear();
  }

  /** 次の局を読む前の状態に戻す。 */
  void clear() {
    Arrays.fill(sizes, 0);
    Arrays.fill(rivers, -1);
  }

  /** 初回と各席の打牌の後に、聴牌していれば記録する。count はそれまでの判断の数。 */
  void read(Engine engine, int count) {
    var events = engine.view(0).events();
    for (int s = 0; s < sizes.length; s++) {
      int river = events.riverSize(s);
      if (river == rivers[s]) continue;
      rivers[s] = river;
      var view = engine.view(s);
      if (view.waits() != 0) add(s, count << BITS | view.liveLeft());
    }
  }

  private void add(int seat, int mark) {
    if (sizes[seat] == marks[seat].length)
      marks[seat] = Arrays.copyOf(marks[seat], 2 * sizes[seat]);
    marks[seat][sizes[seat]++] = mark;
  }

  /** other の at 回目の判断の前から後を、判断の数を shift ずらして足す。 */
  void append(ReadyTrail other, int at, int shift) {
    for (int s = 0; s < sizes.length; s++)
      for (int i = 0; i < other.sizes[s]; i++)
        if (other.marks[s][i] >>> BITS >= at) add(s, other.marks[s][i] + (shift << BITS));
  }

  /** from 回目の判断から後で、初めて聴牌している時の残り牌。無ければ {@link Finish#NEVER}。 */
  int first(int seat, int from) {
    for (int i = 0; i < sizes[seat]; i++)
      if (marks[seat][i] >>> BITS >= from) return marks[seat][i] & ((1 << BITS) - 1);
    return Finish.NEVER;
  }
}
