package com.epsilon.mahjong.shape;

import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.shape.HandShape.Block;

/**
 * {@link ShapeAnalyzer#analyze} と同じ結果を、ブロック（色と字牌）ごとに覚えたキーから求める。通常の形の足りない枚数は 4 つのブロックの
 * キーと面子の数だけで決まるので、ブロックのコードごとに、今のキーと、種類ごとに 1 枚引いた後のキーを覚える。
 *
 * <p>1 回の判断で調べる手は互いに 1〜2 枚しか違わないので、変わらないブロックは覚えた値で足りる。表は直接写像で、同じ位置に入る別の
 * コードは上書きする。作った後はメモリを確保しない。同時に使えるのは 1 スレッドだけ。
 */
public final class ShapeCache {

  /** 位置の数の 2 の対数。 */
  private static final int BITS = 10;

  private static final int KEY_BITS = Byte.SIZE;
  private static final int KEY_MASK = (1 << KEY_BITS) - 1;

  private final ShapeAnalyzer analyzer;

  /**
   * 位置ごとに {@code long} が 2 つ。先頭は下位から、今のキー、9 番目の種類を引いた後のキー、残りがタグ。次は 1〜8 番目の種類を引いた後の
   * キー。引けない種類には今のキーを置く。
   */
  private final long[] words = new long[2 << BITS];

  /** 空の表を作る。有効牌は、ルールで使う牌の種類に限る。 */
  public ShapeCache(Variant variant) {
    analyzer = new ShapeAnalyzer(variant);
  }

  /**
   * {@link ShapeAnalyzer#analyze} と同じ結果を書く。
   *
   * @param hand 手（14 枚なら IllegalArgumentException を投げる）
   * @param out 結果を書く先
   */
  public void analyze(HandShape hand, ShapeAnalyzer.Analysis out) {
    ShapeAnalyzer.requireDrawable(hand);
    int manTag = tag(hand, Block.MAN);
    int pinTag = tag(hand, Block.PIN);
    int souTag = tag(hand, Block.SOU);
    int manAt = find(manTag, hand, Block.MAN);
    int pinAt = find(pinTag, hand, Block.PIN);
    int souAt = find(souTag, hand, Block.SOU);
    int honorAt = find(tag(hand, Block.HONOR), hand, Block.HONOR);
    if (!holds(manAt, manTag) || !holds(pinAt, pinTag) || !holds(souAt, souTag)) {
      // 手の中の 2 つのブロックが同じ位置に入るときは、表を使わずに求める。
      analyzer.analyze(hand, out);
      return;
    }
    int man = key(words[manAt]);
    int pin = key(words[pinAt]);
    int sou = key(words[souAt]);
    int melds = Variant.MAX_MELDS - hand.melds();
    int row = ShapeTables.distanceRow(key(words[honorAt]), melds);
    int manPin = ShapeTables.twoSuits(man, pin);
    int suits = ShapeTables.threeSuits(manPin, sou);
    int standard = ShapeTables.distance(row, suits);
    int chiitoitsu = ShapeAnalyzer.chiitoitsuDistance(hand);
    int kokushi = ShapeAnalyzer.kokushiDistance(hand);
    int best = Math.min(standard, Math.min(chiitoitsu, kokushi));
    long improving = ShapeAnalyzer.specialImproving(hand, best, chiitoitsu, kokushi);
    if (standard == best) {
      improving |=
          suit(manAt, ShapeTables.twoSuits(pin, sou), row, best) << Block.MAN.first()
              | suit(pinAt, ShapeTables.twoSuits(man, sou), row, best) << Block.PIN.first()
              | suit(souAt, manPin, row, best) << Block.SOU.first()
              | honor(honorAt, suits, melds, best) << Block.HONOR.first();
    }
    out.distances(standard, chiitoitsu, kokushi, hand.melds() == 0);
    out.improving = improving & analyzer.drawable(hand);
  }

  /** 引くと足りない枚数が best 未満になる、1 つの色の中の種類。others はほかの 2 色のキー、row は字牌と面子の数の行。 */
  private long suit(int at, int others, int row, int best) {
    long next = words[at + 1];
    return suit(next, others, row, best)
        | suit(next >>> KEY_BITS, others, row, best) << 1
        | suit(next >>> 2 * KEY_BITS, others, row, best) << 2
        | suit(next >>> 3 * KEY_BITS, others, row, best) << 3
        | suit(next >>> 4 * KEY_BITS, others, row, best) << 4
        | suit(next >>> 5 * KEY_BITS, others, row, best) << 5
        | suit(next >>> 6 * KEY_BITS, others, row, best) << 6
        | suit(next >>> 7 * KEY_BITS, others, row, best) << 7
        | suit(words[at] >>> KEY_BITS, others, row, best) << 8;
  }

  /** keys の最下位のキーの色で、足りない枚数が best 未満なら 1、そうでなければ 0。 */
  private static int suit(long keys, int others, int row, int best) {
    return ShapeTables.distance(row, ShapeTables.threeSuits(others, key(keys))) - best >>> 31;
  }

  /** 引くと足りない枚数が best 未満になる、字牌の中の種類。suits は 3 色のキー。 */
  private long honor(int at, int suits, int melds, int best) {
    long next = words[at + 1];
    return honor(next, suits, melds, best)
        | honor(next >>> KEY_BITS, suits, melds, best) << 1
        | honor(next >>> 2 * KEY_BITS, suits, melds, best) << 2
        | honor(next >>> 3 * KEY_BITS, suits, melds, best) << 3
        | honor(next >>> 4 * KEY_BITS, suits, melds, best) << 4
        | honor(next >>> 5 * KEY_BITS, suits, melds, best) << 5
        | honor(next >>> 6 * KEY_BITS, suits, melds, best) << 6;
  }

  /** keys の最下位のキーの字牌で、足りない枚数が best 未満なら 1、そうでなければ 0。 */
  private static int honor(long keys, int suits, int melds, int best) {
    return ShapeTables.distance(ShapeTables.distanceRow(key(keys), melds), suits) - best >>> 31;
  }

  private static int key(long keys) {
    return (int) keys & KEY_MASK;
  }

  /** ブロックのコードと、キーを引く表から決まる 1 以上の値。 */
  private int tag(HandShape hand, Block block) {
    return hand.code(block) * ShapeAnalyzer.KEY_TABLES + analyzer.keyTable(block) + 1;
  }

  /** 手のブロックの位置を返す。覚えていなければ、キーを求めて書く。 */
  private int find(int tag, HandShape hand, Block block) {
    int at = (tag * 0x9E3779B1 >>> Integer.SIZE - BITS) * 2;
    if (!holds(at, tag)) {
      put(at, tag, hand, block);
    }
    return at;
  }

  private boolean holds(int at, int tag) {
    return words[at] >>> 2 * KEY_BITS == tag;
  }

  private void put(int at, int tag, HandShape hand, Block block) {
    int code = hand.code(block);
    long drawable = analyzer.drawable(hand) >>> block.first();
    long now = analyzer.key(block, code);
    long next = 0;
    int weight = 1;
    for (int index = 0; index < Long.BYTES; index++, weight *= Block.RADIX, drawable >>>= 1) {
      long key = (drawable & 1) == 0 ? now : analyzer.key(block, code + weight);
      next |= key << index * KEY_BITS;
    }
    long last = (drawable & 1) == 0 ? now : analyzer.key(block, code + weight);
    words[at] = (long) tag << 2 * KEY_BITS | last << KEY_BITS | now;
    words[at + 1] = next;
  }
}
