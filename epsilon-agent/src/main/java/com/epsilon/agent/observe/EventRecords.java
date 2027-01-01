package com.epsilon.agent.observe;

import com.epsilon.mahjong.engine.EventLog;
import com.epsilon.mahjong.rules.RuleFlag;
import com.epsilon.mahjong.rules.Variant;
import java.util.Arrays;

/**
 * エンジンが記録した公開のイベント（EventLog）を、番号の順に、記録 O のイベントのセクションへ書く。これまでの経過を河や手から
 * 組み立て直さず、エンジンの記録を読む。
 *
 * <p>書き方は 2 つ。{@link #write} は全てのイベントを書く。{@link #append} は 1 本の経路（同じエンジンを進める局面の列）の続きとして、
 * 観測席ごとに前に書いたセクションを持ち、増えたイベントだけを書き足してセクションを丸ごと写す。局の中でエンジンの記録は追記するだけで、
 * 書き換わるのは最後の打牌の鳴いた席だけなので、前に書いた最後のイベントも書き直す。局が変わったら、経路が {@link #reset} を呼ぶ。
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

  /** 種類だけを書いた記録。 */
  private final long discard;

  private final long meld;
  private final long nuki;

  /** 観測席ごとのイベントのセクション（位置 0 から {@link #written} 個のイベントを書いてある。その先は 0）。 */
  private final long[][] sections;

  /** 観測席ごとに、セクションに書いたイベントの数。 */
  private final int[] written;

  public EventRecords(Variant variant) {
    schema = ObservationSchema.of(variant);
    seats = variant.seats();
    discard = kind(ObservationSchema.EventKind.DISCARD);
    meld = kind(ObservationSchema.EventKind.MELD);
    nuki = variant.has(RuleFlag.NUKI) ? kind(ObservationSchema.EventKind.NUKI) : 0;
    sections =
        new long[seats][schema.event.longs(schema.header.max(ObservationSchema.HeaderBits.EVENTS))];
    written = new int[seats];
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
    long author = schema.eventAuthor.bits(relative(log.seat(event), observer));
    return switch (log.kind(event)) {
      case DISCARD -> {
        int calledBy = log.calledBy(event);
        yield discard
            | author
            | schema.discardTile.bits(log.tile(event))
            | schema.discardAka.bits(log.red(event) ? 1 : 0)
            | schema.discardTsumogiri.bits(log.tsumogiri(event) ? 1 : 0)
            | schema.discardRiichi.bits(log.riichi(event) ? 1 : 0)
            | schema.discardCalledBy.bits(
                calledBy == EventLog.NONE ? EventLog.NONE : relative(calledBy, observer));
      }
      case MELD, KAKAN -> meld | author | schema.eventMeld.bits(log.meld(event));
      case NUKI -> nuki | author;
    };
  }

  private long kind(ObservationSchema.EventKind kind) {
    return schema.eventKind.bits(schema.eventKinds.index(kind));
  }

  /** 観測席から見た相対席。 */
  private int relative(int seat, int observer) {
    return seat < observer ? seat - observer + seats : seat - observer;
  }
}
