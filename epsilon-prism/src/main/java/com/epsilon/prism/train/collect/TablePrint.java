package com.epsilon.prism.train.collect;

import com.epsilon.mahjong.engine.ChanceKind;
import com.epsilon.mahjong.engine.ChanceLog;
import com.epsilon.mahjong.engine.Decisions;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.shape.HandShape;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.mahjong.util.SeedMixer;

/**
 * 判断を待つ局面の指紋。全席の手牌・河・面子・立直・点などを、河の順番を問わずに照合する。
 *
 * <p>同じ山から始めた経路が合流できるかは、{@link History} でツモの順も照合する。
 */
final class TablePrint {
  private final Variant variant;
  private final int[] reds;

  TablePrint(Variant variant) {
    this.variant = variant;
    long kinds = variant.tiles().redKinds();
    reds = new int[Long.bitCount(kinds)];
    for (int i = 0; kinds != 0; kinds &= kinds - 1) {
      reds[i++] = Tiles.physicalId(Long.numberOfTrailingZeros(kinds), Tiles.RED_COPY);
    }
  }

  private final HandShape shape = new HandShape();
  private long state;

  /** ツモの後の局面の指紋と、そこまでに全席が判断した回数、ツモの順を記録する。 */
  static final class History {
    private final LongIntMap positions = new LongIntMap();
    private final long[] draws;

    History(Variant variant) {
      draws = new long[variant.liveWall()];
    }

    void clear() {
      positions.clear();
    }

    void add(long print, int count) {
      positions.add(print, count);
    }

    /** 局の終わりに、残り牌の枚数ごとにそこまでのツモの順を記録する。 */
    void complete(Engine engine) {
      order(engine, draws);
    }

    /** 局面とツモの順が一致した時点の判断の回数。無ければ {@link LongIntMap#NONE}。 */
    int match(long print, Engine engine) {
      int at = positions.get(print);
      if (at == LongIntMap.NONE) return at;
      return draws[engine.view(0).liveLeft()] == order(engine, null) ? at : LongIntMap.NONE;
    }

    /** 合流した所から先の記録を、判断の回数をずらして引き継ぐ。 */
    void append(History guide, int at, int shift) {
      guide.positions.each(
          (print, c) -> {
            if (c >= at) positions.add(print, c + shift);
          });
      // 合流前のツモの順も一致している。
      System.arraycopy(guide.draws, 0, draws, 0, draws.length);
    }

    /** 通常のツモと嶺上を分けて引いた席を順に混ぜ、byLeft があれば各ツモまでの値も残す。 */
    private static long order(Engine engine, long[] byLeft) {
      var log = engine.full().chance();
      long hash = 0;
      var variant = engine.view(0).variant();
      int left = variant.liveWall();
      for (int i = 0; i < log.size(); i++) {
        int seat = log.seat(i);
        if (seat == ChanceLog.NO_SEAT) continue;
        hash =
            SeedMixer.mix64(
                hash * 31 + seat + (log.kind(i) == ChanceKind.RINSHAN ? variant.seats() + 1 : 1));
        if (byLeft != null) byLeft[--left] = hash;
      }
      return hash;
    }
  }

  private void add(long value) {
    state = SeedMixer.mix64(state * 31 + value);
  }

  long of(Engine engine) {
    state = 0x7072696e74L;
    var full = engine.full();
    var table = full.seat(0);
    var events = table.events();
    int current = table.current();
    add(table.liveLeft());
    add(table.indicatorCount());
    add(table.kyotaku());
    add(current);
    add(events.interruptions());
    // 引いた牌は、引いた席からしか見えない。
    var last = full.seat(current).last();
    add(last.kind().ordinal());
    add(last.seat());
    add(last.tile());
    add((last.red() ? 1 : 0) | (last.rinshan() ? 2 : 0) | (last.doraPending() ? 4 : 0));
    for (int s = 0; s < variant.seats(); s++) {
      full.copyHand(s, shape);
      long low = 0;
      long high = 0;
      for (long kinds = variant.tiles().kinds(); kinds != 0; kinds &= kinds - 1) {
        int k = Long.numberOfTrailingZeros(kinds);
        if (k < 20) low |= (long) shape.count(k) << 3 * k;
        else high |= (long) shape.count(k) << 3 * (k - 20);
      }
      add(low);
      add(high);
      var seat = full.seat(s);
      long flags = table.ippatsu(s) ? 1 : 0;
      for (int red : reds) flags = flags << 1 | (seat.holds(red) ? 1 : 0);
      add(flags << 1 | (full.furiten(s) ? 1 : 0));
      add(table.riichi(s).ordinal());
      add(table.score(s));
      add(table.nuki(s));
      add(table.riichiSafe(s));
      for (int i = 0; i < table.meldCount(s); i++) add(table.meld(s, i));
      // 河の牌は、順番によらないように足し合わせる。
      long river = 0;
      for (int i = 0; i < events.riverSize(s); i++) {
        int e = events.river(s, i);
        river += SeedMixer.mix64(2L * events.tile(e) + (events.red(e) ? 1 : 0) + 101);
      }
      add(river);
    }
    Decisions d = engine.decisions();
    for (int j = 0; j < d.size(); j++) add(d.seat(j) << 8 | d.legalCount(j));
    return state;
  }
}
