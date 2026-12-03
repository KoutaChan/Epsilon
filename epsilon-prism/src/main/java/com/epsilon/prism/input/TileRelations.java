package com.epsilon.prism.input;

import com.epsilon.agent.facts.MahjongTileRelation;
import com.epsilon.mahjong.tile.Tiles;

/**
 * 牌のトークンどうしの関係の集合。入力の形式が 1 つを選ぶ。関係の種類の番号は、関係のバイアスの表を引くコードになる。
 *
 * <p>どの集合でも、{@link MahjongTileRelation} の種類は ordinal と同じ番号を使う。集合が足す種類は、その後ろの番号を使う。
 */
public enum TileRelations {
  /** {@link MahjongTileRelation} の種類だけ。 */
  STANDARD,
  /**
   * 色の違う数牌どうしを、キーの数字からクエリの数字を引いた差でも分ける。差が ±1・±2 の組は {@link CrossSuitDelta} の種類になり、
   * 差が 0 の組は {@link MahjongTileRelation#CROSS_SUIT_SAME_RANK}、それより遠い組は {@link MahjongTileRelation#CROSS_SUIT_OTHER} のまま。
   */
  CROSS_SUIT_RANK_DELTA;

  /** {@link #CROSS_SUIT_RANK_DELTA} が足す種類。番号は {@link MahjongTileRelation} の種類の数 + ordinal。 */
  public enum CrossSuitDelta {
    MINUS_2(-2),
    MINUS_1(-1),
    PLUS_1(1),
    PLUS_2(2);

    private final int delta;

    CrossSuitDelta(int delta) {
      this.delta = delta;
    }

    /** キーの数字 − クエリの数字。 */
    public int delta() {
      return delta;
    }

    /** 関係の種類の番号。 */
    public int id() {
      return BASE + ordinal();
    }
  }

  private static final int BASE = MahjongTileRelation.values().length;

  /** 関係の種類の数。 */
  public int classes() {
    return this == STANDARD ? BASE : BASE + CrossSuitDelta.values().length;
  }

  /**
   * クエリの牌から見た、キーの牌の関係の種類の番号を返す。
   *
   * @param query クエリの牌の種類
   * @param key キーの牌の種類
   * @return 種類の番号
   */
  public int between(int query, int key) {
    MahjongTileRelation standard = MahjongTileRelation.between(query, key);
    if (this == CROSS_SUIT_RANK_DELTA && standard == MahjongTileRelation.CROSS_SUIT_OTHER) {
      int delta = Tiles.number(key) - Tiles.number(query);
      for (CrossSuitDelta added : CrossSuitDelta.values()) {
        if (added.delta == delta) {
          return added.id();
        }
      }
    }
    return standard.ordinal();
  }

  /**
   * この集合の種類の組が、{@link #STANDARD} で持つ種類の番号を返す。
   *
   * @param id この集合の種類の番号
   * @return {@link MahjongTileRelation} の ordinal
   */
  public int standard(int id) {
    if (id < 0 || id >= classes()) {
      throw new IllegalArgumentException("no tile relation " + id + " in " + this);
    }
    return id < BASE ? id : MahjongTileRelation.CROSS_SUIT_OTHER.ordinal();
  }

  /**
   * 牌のトークンの組ごとに、関係の種類の番号を並べた表を返す。添字は「クエリ × トークンの数 ＋ キー」。
   *
   * @param tokens 牌のトークンの並び
   * @return 表
   */
  public int[] table(TileTokens tokens) {
    int count = tokens.count();
    int[] table = new int[count * count];
    for (int query = 0; query < count; query++) {
      for (int key = 0; key < count; key++) {
        table[query * count + key] = between(tokens.kind(query), tokens.kind(key));
      }
    }
    return table;
  }

  /** フィンガープリントに書く、種類の名前と番号の並び。 */
  String describe() {
    StringBuilder text = new StringBuilder(name());
    if (this == CROSS_SUIT_RANK_DELTA) {
      for (CrossSuitDelta added : CrossSuitDelta.values()) {
        text.append(',').append(added).append('=').append(added.id());
      }
    }
    return text.toString();
  }
}
