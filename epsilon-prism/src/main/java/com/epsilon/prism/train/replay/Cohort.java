package com.epsilon.prism.train.replay;

import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;

/** 貯めている 1 つの組と、ネットワークごとの読んだ回数。 */
final class Cohort {

  /** 届いた順の番号。 */
  final int number;

  /** 比較の件数。 */
  final int rows;

  /** ファイルのバイト数。 */
  final int bytes;

  private final int[] uses;
  private final long[] last;

  Cohort(int number, int rows, int bytes, int networks) {
    this.number = number;
    this.rows = rows;
    this.bytes = bytes;
    uses = new int[networks];
    last = new long[networks];
  }

  static Cohort read(DataInput in, int networks) throws IOException {
    var cohort = new Cohort(in.readInt(), in.readInt(), in.readInt(), networks);
    for (int k = 0; k < networks; k++) {
      cohort.uses[k] = in.readInt();
      cohort.last[k] = in.readLong();
    }
    return cohort;
  }

  void write(DataOutput out) throws IOException {
    out.writeInt(number);
    out.writeInt(rows);
    out.writeInt(bytes);
    for (int k = 0; k < uses.length; k++) {
      out.writeInt(uses[k]);
      out.writeLong(last[k]);
    }
  }

  /** ネットワークが、組の全ての比較を読み終えた回数。 */
  int uses(int network) {
    return uses[network];
  }

  /** ネットワークが最後に読み終えた時に、そのネットワークが読んでいた行数。 */
  long last(int network) {
    return last[network];
  }

  /** どのネットワークも読み終えた回数。 */
  int leastUses() {
    int least = Integer.MAX_VALUE;
    for (int count : uses) least = Math.min(least, count);
    return least;
  }

  void finish(int network, long clock) {
    uses[network]++;
    last[network] = clock;
  }
}
