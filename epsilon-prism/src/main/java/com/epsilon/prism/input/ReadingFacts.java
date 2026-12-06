package com.epsilon.prism.input;

import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.prism.input.EventTable.PublicEvent;
import java.util.Arrays;

/**
 * 相手の待ちを読む材料になる事実を、公開のイベントだけから求める。持つのは、相手ごとの「手が変わってから通った牌」。その相手の手が最後に
 * 変わったイベントより後に、ほかの席が捨てた牌の種類で、手が変わるのは、手出しの打牌・チー・ポン・槓・北抜き。ツモ切りでは変わらない。
 * まだ手が変わっていない相手では、ほかの席のこれまでの全ての打牌になる。鳴かれた打牌も数える。判断ごとに 1 回作り、メモリを割り当てない。
 *
 * <p>その相手の最後の打牌より後に通った牌（{@link TileSafety.Safety#PASSED_THIS_CYCLE}）を含み、ツモ切りが続いた間に通った牌がそれに加わる。
 * 手が同じだった間に通った牌なので、その相手がロンできたのに見送った牌か、その時点の手では待ちでなかった牌になる。
 */
public final class ReadingFacts {

  private final long[] passed;
  private final long[] discarded;

  public ReadingFacts(int seats) {
    passed = new long[seats];
    discarded = new long[seats];
  }

  /**
   * 判断の時点の事実を作る。イベントを後ろから 1 回読む。
   *
   * @param events 公開のイベント
   */
  public void load(EventTable events) {
    Arrays.fill(discarded, 0L);
    int remaining = (1 << passed.length) - 2;
    for (int e = events.events() - 1; e >= 0 && remaining != 0; e--) {
      int seat = events.author(e);
      boolean discard = events.kind(e) == PublicEvent.DISCARD;
      if ((remaining >>> seat & 1) != 0 && !(discard && events.tsumogiri(e))) {
        passed[seat] = discardedByOthers(seat);
        remaining ^= 1 << seat;
      }
      if (discard) {
        discarded[seat] |= Tiles.bit(events.tile(e));
      }
    }
    for (; remaining != 0; remaining &= remaining - 1) {
      int seat = Integer.numberOfTrailingZeros(remaining);
      passed[seat] = discardedByOthers(seat);
    }
  }

  private long discardedByOthers(int seat) {
    long kinds = 0L;
    for (int other = 0; other < discarded.length; other++) {
      if (other != seat) {
        kinds |= discarded[other];
      }
    }
    return kinds;
  }

  /**
   * 相手の手が最後に変わってから、ほかの席が捨てた牌の種類のマスクを返す。
   *
   * @param seat 相手の相対席（1 以上）
   * @return 牌の種類のマスク
   */
  public long passedSinceChange(int seat) {
    return passed[seat];
  }
}
