package com.epsilon.prism.train.learn;

import com.epsilon.prism.input.TileTokens;
import com.epsilon.prism.model.TileNeighborhood;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 盤の段で和を取る牌の集合。空の集合、牌 1 枚ずつ、2 枚以上の異なる集合の順に番号を付ける。
 *
 * @param members 集合ごとの、牌のビット
 * @param indices [牌, 組] ごとの、和を取る集合の番号
 * @param mirrored [牌, 組] ごとの、その牌を組の和に含む牌の集合の番号
 */
record BoardSets(long[] members, short[] indices, short[] mirrored) {
  /** 牌の並びと組の範囲から作る。 */
  static BoardSets of(TileTokens tokens) {
    int tiles = tokens.count();
    int groups = TileNeighborhood.COUNT;
    int[] bits = TileNeighborhood.memberships(tokens);
    Map<Long, Integer> numbers = new LinkedHashMap<>();
    List<Long> members = new ArrayList<>();
    add(numbers, members, 0);
    for (int tile = 0; tile < tiles; tile++) add(numbers, members, 1L << tile);
    var indices = new short[tiles * groups];
    var mirrored = new short[tiles * groups];
    for (int tile = 0; tile < tiles; tile++)
      for (int g = 0; g < groups; g++) {
        long read = 0;
        long readers = 0;
        for (int other = 0; other < tiles; other++) {
          if ((bits[tile * tiles + other] >>> g & 1) != 0) read |= 1L << other;
          if ((bits[other * tiles + tile] >>> g & 1) != 0) readers |= 1L << other;
        }
        indices[tile * groups + g] = add(numbers, members, read);
        mirrored[tile * groups + g] = add(numbers, members, readers);
      }
    return new BoardSets(members.stream().mapToLong(m -> m).toArray(), indices, mirrored);
  }

  private static short add(Map<Long, Integer> numbers, List<Long> members, long set) {
    return numbers
        .computeIfAbsent(
            set,
            s -> {
              members.add(s);
              return members.size() - 1;
            })
        .shortValue();
  }
}
