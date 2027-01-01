package com.epsilon.prism.input;

import com.epsilon.mahjong.action.Meld;
import com.epsilon.mahjong.rules.Vocabulary;
import com.epsilon.prism.input.EventTable.PublicEvent;
import com.epsilon.prism.input.InputSchema.EventField;
import com.epsilon.prism.input.InputSchema.RelationAttribute;
import java.util.Arrays;

/**
 * 公開のイベントの列と、イベントの関係の属性を、行の下書きに書く。列ごとに全てのイベントを回らず、イベント 1 つにつき 1 回で全ての列を書く。
 *
 * <p>{@link InputGeneration#V4} では、どの値も、そのイベントが公開された時に決まり、後のイベントで変わらない。{@link InputGeneration#V2} の
 * 鳴いた席と、席の立直宣言・最後の打牌の位置は、今の判断の時点の値を書く。
 */
final class EventColumns {
  private final boolean publicOrder;
  private final byte[] category;
  private final int width;
  private final byte[] relation;
  private final int relationWidth;
  private final int firstEvent;

  private final int kind;
  private final int author;
  private final int tile;
  private final int aka;
  private final int tsumogiri;
  private final int declaration;
  private final int calledBy;
  private final int calledTile;
  private final int source;
  private final int akaSource;
  private final int discardIndex;
  private final int inRiichi;

  private final int tileAttribute;
  private final int ownerAttribute;
  private final int eventAttribute;
  private final int riichiAttribute;
  private final int discardAttribute;
  private final int linkAttribute;

  /** enum の定数ごとの ID。 */
  private final byte[] kinds;

  private final byte[] akaSources;
  private final int discards;
  private final int seats;

  /** 席ごとの、ここまでの最後の打牌の位置の ID。 */
  private final byte[] lastDiscard;

  /**
   * @param format 入力の形式
   * @param category イベントのカテゴリの下書き
   * @param relation 関係の属性の下書き
   */
  EventColumns(InputFormat format, byte[] category, byte[] relation) {
    publicOrder = format.generation() == InputGeneration.V4;
    this.category = category;
    this.relation = relation;
    var events = format.event();
    width = events.width();
    kind = events.column(EventField.KIND, 0);
    author = events.column(EventField.AUTHOR, 0);
    tile = events.column(EventField.TILE, 0);
    aka = events.column(EventField.AKA, 0);
    tsumogiri = events.column(EventField.TSUMOGIRI, 0);
    declaration = events.column(EventField.RIICHI_DECLARATION, 0);
    calledBy = events.column(EventField.CALLED_BY, 0);
    calledTile = events.column(EventField.CALLED_TILE, 0);
    source = events.column(EventField.SOURCE, 0);
    akaSource = events.column(EventField.AKA_SOURCE, 0);
    discardIndex = events.column(EventField.DISCARD_INDEX, 0);
    inRiichi = events.column(EventField.AUTHOR_IN_RIICHI, 0);
    var attributes = format.relation();
    relationWidth = attributes.width();
    firstEvent = format.fixedTokens();
    tileAttribute = attributes.column(RelationAttribute.TILE, 0);
    ownerAttribute = attributes.column(RelationAttribute.OWNER, 0);
    eventAttribute = attributes.column(RelationAttribute.EVENT, 0);
    riichiAttribute = attributes.column(RelationAttribute.OWNER_RIICHI_EVENT, 0);
    discardAttribute = attributes.column(RelationAttribute.OWNER_LAST_DISCARD_EVENT, 0);
    linkAttribute = attributes.column(RelationAttribute.LINK, 0);
    kinds = ids(PublicEvent.class, events.spec(EventField.KIND));
    akaSources = ids(Meld.AkaSource.class, events.spec(EventField.AKA_SOURCE));
    discards = events.spec(EventField.DISCARD_INDEX).vocabulary() - 1;
    seats = format.seats();
    lastDiscard = new byte[seats];
  }

  /** 定数の番号ごとの ID を作る。語彙に無い定数は {@link Ids#NONE} にする。 */
  private static <E extends Enum<E>> byte[] ids(Class<E> type, FieldSpec spec) {
    E[] constants = type.getEnumConstants();
    var ids = new byte[constants.length];
    @SuppressWarnings("unchecked")
    var values = (Vocabulary<E>) spec.values();
    for (E constant : constants) {
      if (values.contains(constant)) ids[constant.ordinal()] = (byte) Ids.of(values, constant);
    }
    return ids;
  }

  /** 定数の ID を返す。語彙に無い定数は拒む。 */
  private static byte id(byte[] ids, Enum<?> value) {
    byte id = ids[value.ordinal()];
    if (id == Ids.NONE)
      throw new IllegalArgumentException("Value outside the vocabulary: " + value);
    return id;
  }

  void write(RowFacts row) {
    EventTable events = row.events;
    Arrays.fill(lastDiscard, (byte) Ids.NONE);
    for (int position = 0; position < events.publicEvents(); position++) {
      int at = position * width;
      int to = (firstEvent + position) * relationWidth;
      int e = events.entity(position);
      relation[to + eventAttribute] = (byte) (position + 1);
      if (e < 0) {
        byte id = (byte) (row.eventTile(row.observation.indicatorTile(-e)) + 1);
        category[at + kind] = id(kinds, PublicEvent.DORA_INDICATOR);
        category[at + tile] = id;
        relation[to + tileAttribute] = id;
        relation[to + linkAttribute] = (byte) (events.position(events.kanEvent(-1 - e)) + 1);
        continue;
      }
      PublicEvent type = events.kind(e);
      int who = events.author(e);
      int declared = events.riichiDeclaration(who);
      byte id = (byte) (row.eventTile(events.tile(e)) + 1);
      byte seat = (byte) (who + 1);
      category[at + kind] = id(kinds, type);
      category[at + author] = seat;
      category[at + tile] = id;
      relation[to + tileAttribute] = id;
      relation[to + ownerAttribute] = seat;
      if (type == PublicEvent.DISCARD) {
        category[at + aka] = flag(events.aka(e));
        category[at + tsumogiri] = flag(events.tsumogiri(e));
        category[at + declaration] = flag(declared == e);
        category[at + discardIndex] = (byte) Ids.index(events.discardIndex(e), discards);
        if (!publicOrder) category[at + calledBy] = (byte) (events.calledBy(e) + 1);
        lastDiscard[who] = (byte) (position + 1);
      } else if (type != PublicEvent.NUKI) {
        writeMeld(row, at, seat, who, events.meld(e));
        relation[to + linkAttribute] = (byte) (events.position(events.link(e)) + 1);
      }
      if (declared >= 0 && declared < e) category[at + inRiichi] = 1;
      if (publicOrder) {
        relation[to + discardAttribute] = lastDiscard[who];
        if (declared >= 0 && declared <= e)
          relation[to + riichiAttribute] = (byte) (row.declaration[who] + 1);
      } else {
        relation[to + discardAttribute] = (byte) (row.lastDiscard[who] + 1);
        relation[to + riichiAttribute] = (byte) (row.declaration[who] + 1);
      }
    }
  }

  private void writeMeld(RowFacts row, int at, byte seat, int who, Meld meld) {
    if (publicOrder && meld.type() != Meld.Type.ANKAN && meld.type() != Meld.Type.KAKAN) {
      category[at + calledBy] = seat;
    }
    category[at + calledTile] = (byte) (row.eventTile(meld.called()) + 1);
    if (meld.source() != Meld.RelativeSource.NONE) {
      category[at + source] = (byte) (meld.source().seat(who, seats) + 1);
    }
    category[at + akaSource] = id(akaSources, meld.aka());
  }

  private static byte flag(boolean value) {
    return value ? (byte) 1 : 0;
  }
}
