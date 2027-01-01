package com.epsilon.prism.train.collect;

import com.epsilon.prism.train.compare.Kind;
import java.util.List;
import org.slf4j.Logger;

/** 方策を替えた時点での累計。進行中の対局も含むため、区切りでは数件前後する。 */
final class Totals {
  private final long time = System.nanoTime();
  private final long[] counts = new long[Kind.values().length];
  private long decisions;
  private long games;
  private long rows;
  private long batches;
  private double busy;

  Totals(List<SelfPlay> players, List<Member> members) {
    for (var player : players) {
      decisions += player.decisions;
      games += player.finished;
      for (int i = 0; i < counts.length; i++) counts[i] += player.counts[i];
    }
    for (var member : members) {
      for (var pool : member.pools) {
        if (pool == null) continue;
        rows += pool.rows();
        batches += pool.batches();
        busy += pool.seconds();
      }
    }
  }

  /** ポートの稼働は、符号化と GPU の完了待ちを含め、平均でいくつの窓口が動いていたか。 */
  void report(Logger log, int policy, Totals before) {
    double seconds = (time - before.time) * 1e-9;
    long comparisons = 0;
    var kinds = new StringBuilder();
    for (var kind : Kind.values()) {
      long count = counts[kind.ordinal()] - before.counts[kind.ordinal()];
      comparisons += count;
      kinds.append(' ').append(kind).append('=').append(count);
    }
    double mean = (rows - before.rows) / (double) Math.max(1, batches - before.batches);
    log.info(
        "Collected policy={} seconds={} decisions={} comparisons={} games={} meanRows={}"
            + " busyPorts={}{}",
        policy,
        "%.2f".formatted(seconds),
        decisions - before.decisions,
        comparisons,
        games - before.games,
        "%.1f".formatted(mean),
        "%.2f".formatted((busy - before.busy) / seconds),
        kinds);
  }
}
