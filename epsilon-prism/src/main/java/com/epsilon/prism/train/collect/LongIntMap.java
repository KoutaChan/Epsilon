package com.epsilon.prism.train.collect;

import java.util.Arrays;

/** 良く混ざった long の鍵から、0以上の int を引く小さな表。鍵の0は使えない。 */
final class LongIntMap {
  static final int NONE = -1;

  private long[] keys = new long[32];
  private int[] values = new int[32];
  private int size;

  interface Visit {
    void at(long key, int value);
  }

  private int slot(long key) {
    int mask = keys.length - 1;
    int i = (int) (key ^ key >>> 32) & mask;
    while (keys[i] != 0 && keys[i] != key) i = i + 1 & mask;
    return i;
  }

  /** 無ければ {@link #NONE}。 */
  int get(long key) {
    int i = slot(key);
    return keys[i] == 0 ? NONE : values[i];
  }

  /** まだ無い鍵だけを足す。 */
  void add(long key, int value) {
    if (2 * size >= keys.length) grow();
    int i = slot(key);
    if (keys[i] != 0) return;
    keys[i] = key;
    values[i] = value;
    size++;
  }

  /** 全ての鍵を消す。広げた領域は次も使う。 */
  void clear() {
    if (size > 0) Arrays.fill(keys, 0);
    size = 0;
  }

  void each(Visit visit) {
    for (int i = 0; i < keys.length; i++) if (keys[i] != 0) visit.at(keys[i], values[i]);
  }

  private void grow() {
    long[] old = keys;
    int[] held = values;
    keys = new long[2 * old.length];
    values = new int[keys.length];
    for (int i = 0; i < old.length; i++)
      if (old[i] != 0) {
        int j = slot(old[i]);
        keys[j] = old[i];
        values[j] = held[i];
      }
  }
}
