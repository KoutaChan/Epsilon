package com.epsilon.prism.model;

import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.prism.input.TileTokens;

/** 盤の段が和を取る、牌の近傍の組。宣言の順は、和を混ぜる重みの列の順でもある。 */
public enum TileNeighborhood {
  /** 同じ牌。 */
  SELF,
  /** 同じ色で、数字が 1 つ小さい牌。 */
  LEFT_ONE,
  RIGHT_ONE,
  LEFT_TWO,
  RIGHT_TWO,
  /** ほかの色の、同じ数字の牌。 */
  OTHER_SUITS_SAME_RANK,
  /** 同じ色の数牌。 */
  WHOLE_SUIT,
  /** 字牌どうし。 */
  HONOR_FAMILY,
  /** 全ての牌。 */
  ALL,
  LEFT_THREE,
  RIGHT_THREE;

  /** 組の数。 */
  public static final int COUNT = values().length;

  /** 牌 tile のこの組に、牌 other が入るか。どちらも牌の種類。 */
  private boolean contains(int tile, int other) {
    Tiles.Group suit = Tiles.Group.of(tile);
    boolean together = suit == Tiles.Group.of(other);
    boolean run = together && suit.suited();
    return switch (this) {
      case SELF -> other == tile;
      case LEFT_ONE -> run && other == tile - 1;
      case RIGHT_ONE -> run && other == tile + 1;
      case LEFT_TWO -> run && other == tile - 2;
      case RIGHT_TWO -> run && other == tile + 2;
      case LEFT_THREE -> run && other == tile - 3;
      case RIGHT_THREE -> run && other == tile + 3;
      case OTHER_SUITS_SAME_RANK ->
          !together
              && suit.suited()
              && Tiles.Group.of(other).suited()
              && Tiles.number(tile) == Tiles.number(other);
      case WHOLE_SUIT -> run;
      case HONOR_FAMILY -> together && !suit.suited();
      case ALL -> true;
    };
  }

  /** 牌のトークンの組 [牌, 足す牌] ごとの、入る組のビット。ビットの位置は宣言の順。 */
  public static int[] memberships(TileTokens tokens) {
    int tiles = tokens.count();
    int[] bits = new int[tiles * tiles];
    for (int tile = 0; tile < tiles; tile++) {
      for (int other = 0; other < tiles; other++) {
        for (TileNeighborhood group : values()) {
          if (group.contains(tokens.kind(tile), tokens.kind(other))) {
            bits[tile * tiles + other] |= 1 << group.ordinal();
          }
        }
      }
    }
    return bits;
  }

  /** 組の和を取る行列 [牌 × 組, 足す牌]。組に入る牌で 1。 */
  static float[] sums(TileTokens tokens) {
    int tiles = tokens.count();
    int[] bits = memberships(tokens);
    float[] sums = new float[tiles * COUNT * tiles];
    for (int tile = 0; tile < tiles; tile++) {
      for (int group = 0; group < COUNT; group++) {
        for (int other = 0; other < tiles; other++) {
          sums[(tile * COUNT + group) * tiles + other] = bits[tile * tiles + other] >>> group & 1;
        }
      }
    }
    return sums;
  }

  /** 組に入る牌の数の、牌についての平均。1 枚も入らない牌は数えない。 */
  static float averageSize(TileTokens tokens, TileNeighborhood group) {
    int pairs = 0;
    int occupied = 0;
    for (int tile = 0; tile < tokens.count(); tile++) {
      int size = 0;
      for (int other = 0; other < tokens.count(); other++) {
        if (group.contains(tokens.kind(tile), tokens.kind(other))) size++;
      }
      pairs += size;
      if (size > 0) occupied++;
    }
    return (float) pairs / occupied;
  }
}
