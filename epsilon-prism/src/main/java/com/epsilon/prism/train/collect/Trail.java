package com.epsilon.prism.train.collect;

import com.epsilon.mahjong.engine.Decisions;
import com.epsilon.mahjong.engine.EventKind;
import com.epsilon.mahjong.engine.EventLog;
import com.epsilon.mahjong.util.SeedMixer;
import java.util.Arrays;

/**
 * 局の公開の出来事の指紋。1つの席が切った牌だけを伏せた指紋を、伏せる席ごとに持つ。
 *
 * <p>同じ配牌と同じツモ順の2つの続きで値が同じなら、他家の手牌と、伏せた席の河のほかの公開の情報は全て同じになる。
 */
final class Trail {
  private final long[] states;

  Trail(int seats) {
    states = new long[seats];
  }

  private int size;

  /** 新しい局を読む前の状態に戻す。 */
  void clear() {
    Arrays.fill(states, 0);
    size = 0;
  }

  /** 前に読んだ所から後の出来事を足す。 */
  void read(EventLog events) {
    for (; size < events.size(); size++) {
      var kind = events.kind(size);
      int author = events.seat(size);
      long plain = 1 + author + (long) states.length * kind.ordinal();
      long full = plain;
      if (kind == EventKind.DISCARD) {
        if (events.riichi(size)) plain += 1L << 8;
        full = plain + ((long) events.tile(size) + 1 << 16);
        if (events.red(size)) full += 1L << 9;
        if (events.tsumogiri(size)) full += 1L << 10;
      } else full = plain += (long) events.meld(size) + 2 << 16;
      for (int s = 0; s < states.length; s++)
        states[s] = SeedMixer.mix64(states[s] * 31 + (s == author ? plain : full));
    }
  }

  /** 判断の席と合法手の指紋。 */
  static long offer(Decisions d, int j) {
    long x = SeedMixer.mix64(d.seat(j) + 1);
    for (int i = 0; i < d.legalCount(j); i++) x = SeedMixer.mix64(x * 31 + d.legal(j, i));
    return x;
  }

  /** 席 hidden が切った牌を伏せた、判断 offer の鍵。 */
  long key(int hidden, long offer) {
    return SeedMixer.mix64(states[hidden] ^ offer);
  }
}
