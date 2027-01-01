package com.epsilon.prism.train.replay;

import java.util.LinkedHashSet;
import java.util.TreeMap;

/** 1 本のネットワークが、開いていない組を読む順。まだ読んでいない組を届いた順に渡し、その後は、間隔が明けて間もない組から渡す。 */
final class ReadingOrder {

  /** 読み終えた時の行数の順。同じなら届いた順。 */
  private record Position(long last, int number) implements Comparable<Position> {
    @Override
    public int compareTo(Position other) {
      int order = Long.compare(last, other.last);
      return order != 0 ? order : Integer.compare(number, other.number);
    }
  }

  private final int network;
  private final LinkedHashSet<Cohort> unread = new LinkedHashSet<>();
  private final TreeMap<Position, Cohort> waiting = new TreeMap<>();
  private long unreadRows;

  ReadingOrder(int network) {
    this.network = network;
  }

  private Position position(Cohort cohort) {
    return new Position(cohort.last(network), cohort.number);
  }

  /** 次に読めるようにする。 */
  void add(Cohort cohort) {
    if (cohort.uses(network) > 0) {
      waiting.put(position(cohort), cohort);
    } else if (unread.add(cohort)) {
      unreadRows += cohort.rows;
    }
  }

  void remove(Cohort cohort) {
    if (unread.remove(cohort)) unreadRows -= cohort.rows;
    waiting.remove(position(cohort));
  }

  /**
   * 今読める行数。want に届いたら、そこで数えるのをやめる。
   *
   * @param due 読み終えた時の行数がこれ以下の組は、読み直してよい
   */
  long available(long due, long want) {
    long rows = unreadRows;
    for (var entry : waiting.entrySet()) {
      if (rows >= want || entry.getKey().last > due) break;
      rows += entry.getValue().rows;
    }
    return rows;
  }

  /** 次に読む組を取り出す。無ければ null。 */
  Cohort next(long due) {
    if (!unread.isEmpty()) {
      Cohort cohort = unread.removeFirst();
      unreadRows -= cohort.rows;
      return cohort;
    }
    // 長く経った組から渡すと、どのネットワークも同じ組を同じ頃に読み直す。
    var latest = waiting.floorEntry(new Position(due, Integer.MAX_VALUE));
    if (latest == null) return null;
    waiting.remove(latest.getKey());
    return latest.getValue();
  }
}
