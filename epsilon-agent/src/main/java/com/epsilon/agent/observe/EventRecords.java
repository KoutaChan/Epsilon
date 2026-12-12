package com.epsilon.agent.observe;

import com.epsilon.agent.observe.ObservationSchema.DiscardBits;
import com.epsilon.agent.observe.ObservationSchema.EventBits;
import com.epsilon.agent.observe.ObservationSchema.MeldBits;
import com.epsilon.mahjong.engine.EventKind;
import com.epsilon.mahjong.engine.EventLog;
import com.epsilon.mahjong.rules.Variant;
import java.util.Arrays;

/**
 * エンジンが記録した公開のイベント（EventLog）を、番号の順に、記録 O のイベントのセクションへ書く。これまでの経過を河や手から
 * 組み立て直さず、エンジンの記録を読む。
 *
 * <p>書き方は 2 つ。{@link #write} は全てのイベントを書く。{@link #append} は 1 本の経路（同じエンジンを進める局面の列）の続きとして、
 * 観測席ごとに前に書いたセクションを持ち、増えたイベントだけを書き足してセクションを丸ごと写す。局の中でエンジンの記録は追記するだけで、
 * 書き換わるのは最後の打牌の鳴いた席だけなので、前に書いた最後のイベントも書き直す。局が変わったら、経路が {@link #reset} を呼ぶ。
 * 局面を写して分けた経路は、親のセクションの写しから始める（{@link #EventRecords(EventRecords)}）。
 * スレッドセーフではない。
 *
 * <p>席は観測席から見た相対席で書く。鳴いた席も相対席で書き、鳴かれていなければ −1 にする。イベントの番号は記録の中の位置
 * そのものなので、フィールドには書かない。ポンのイベントは、後で加槓してもポンの面子のまま書く。加槓は、O の副露のイベントとして
 * 加槓の面子を書く。鳴かれた打牌と副露が合っているか（鳴きは元の打牌の直後か、加槓は自分のポンからか）は、エンジンが記録を書く
 * ときに確かめるので、ここでは確かめない。北抜きは種類と席だけを書く。イベントごとに {@code long} に詰めてから丸ごと書く。作った後は
 * メモリを確保しない。
 */
public final class EventRecords {

  private final ObservationSchema schema;
  private final int seats;
  private final int discard;
  private final int meld;
  private final int nuki;

  /** 観測席ごとのイベントのセクション（位置 0 から {@link #written} 個のイベントを書いてある。その先は 0）。 */
  private final long[][] sections;

  /** 観測席ごとに、セクションに書いたイベントの数。 */
  private final int[] written;

  public EventRecords(Variant variant) {
    schema = ObservationSchema.of(variant);
    seats = variant.seats();
    discard = schema.eventKinds.index(ObservationSchema.EventKind.DISCARD);
    meld = schema.eventKinds.index(ObservationSchema.EventKind.MELD);
    nuki =
        schema.eventKinds.contains(ObservationSchema.EventKind.NUKI)
            ? schema.eventKinds.index(ObservationSchema.EventKind.NUKI)
            : -1;
    sections =
        new long[seats][schema.event.longs(schema.header.max(ObservationSchema.HeaderBits.EVENTS))];
    written = new int[seats];
  }

  /**
   * 写した局面から始める経路のセクションを、親の経路のセクションの写しで作る。写した局面のエンジンの記録は親の記録と同じなので、続きを
   * 書き足せる。
   *
   * @param parent 写した元の経路のセクション
   */
  public EventRecords(EventRecords parent) {
    schema = parent.schema;
    seats = parent.seats;
    discard = parent.discard;
    meld = parent.meld;
    nuki = parent.nuki;
    sections = new long[seats][];
    for (int seat = 0; seat < seats; seat++) sections[seat] = parent.sections[seat].clone();
    written = parent.written.clone();
  }

  /** 経路が次の局に入った。全ての観測席のセクションを捨てる。 */
  public void reset() {
    for (int seat = 0; seat < seats; seat++) {
      Arrays.fill(sections[seat], 0, schema.event.longs(written[seat]), 0L);
      written[seat] = 0;
    }
  }

  /**
   * エンジンの記録にある全てのイベントを、記録 O のイベントのセクションに書く。経路のセクションは使わない。
   *
   * @param log エンジンが記録した公開のイベント
   * @param observer 観測席（絶対席）
   * @param words 書く先の配列（イベントのセクションは 0 で埋めてあること）
   * @param at 書く先の配列で、イベントのセクションが始まる添字
   */
  void write(EventLog log, int observer, long[] words, int at) {
    for (int event = 0, events = log.size(); event < events; event++) {
      schema.event.putRecord(words, at, event, record(log, event, observer));
    }
  }

  /**
   * {@link #write} と同じセクションを、経路の続きとして作る。観測席のセクションに、前に書いた最後のイベントと増えたイベントを書いてから
   * 写す。
   *
   * @throws IllegalStateException 前に書いたときよりイベントが少ない（局が変わったのに {@link #reset} が呼ばれていない）とき
   */
  void append(EventLog log, int observer, long[] words, int at) {
    long[] section = sections[observer];
    int events = log.size(), from = written[observer];
    if (events < from) {
      throw new IllegalStateException(
          "Event log shrank from " + from + " to " + events + " without a reset");
    }
    for (int event = Math.max(0, from - 1); event < events; event++) {
      schema.event.putRecord(section, 0, event, record(log, event, observer));
    }
    written[observer] = events;
    System.arraycopy(section, 0, words, at, schema.event.longs(events));
  }

  /** 1 つのイベントの記録を {@code long} に詰める。 */
  private long record(EventLog log, int event, int observer) {
    int author = Math.floorMod(log.seat(event) - observer, seats);
    EventKind kind = log.kind(event);
    return switch (kind) {
      case DISCARD -> {
        int calledBy = log.calledBy(event);
        long word = head(discard, author);
        word = schema.discard.with(word, DiscardBits.TILE, log.tile(event));
        word = schema.discard.with(word, DiscardBits.AKA, log.red(event) ? 1 : 0);
        word = schema.discard.with(word, DiscardBits.TSUMOGIRI, log.tsumogiri(event) ? 1 : 0);
        word = schema.discard.with(word, DiscardBits.RIICHI, log.riichi(event) ? 1 : 0);
        yield schema.discard.with(
            word,
            DiscardBits.CALLED_BY,
            calledBy == EventLog.NONE ? EventLog.NONE : Math.floorMod(calledBy - observer, seats));
      }
      case MELD, KAKAN -> schema.meld.with(head(meld, author), MeldBits.MELD, log.meld(event));
      case NUKI -> head(nuki, author);
    };
  }

  /** イベントの記録のうち、どの種類にも共通する先頭部分（種類と、イベントを起こした席）を詰めた {@code long}。 */
  private long head(int kind, int author) {
    return schema.event.with(schema.event.with(0L, EventBits.KIND, kind), EventBits.AUTHOR, author);
  }
}
