package com.epsilon.prism.train;

/** 方策を公開する区切りと、学習率の倍率。行数は、1 本のネットワークが読んだ比較の数で数える。 */
final class Schedule {

  /**
   * 前の公開から次の公開までの区間。
   *
   * @param start 始まりの行数
   * @param end 終わりの行数。この行数以上を読んだ歩で終わる
   * @param cooling 学習率を下げる、終わりの割合
   * @param cycle 1 度だけ公開する周期か。偽なら、初めの短い区間
   */
  record Phase(long start, long end, double cooling, boolean cycle) {

    /** rows 行を読んだ時の、学習率を下げる間の進み。保つ間は 0、終わりは 1。 */
    private double fallen(long rows) {
      double left = Math.max(0, (double) (end - rows) / (end - start));
      return Math.max(0, 1 - left / cooling);
    }

    /** rows 行を読み終える歩で、学習率を下げているか。 */
    boolean falls(long rows) {
      return fallen(rows) > 0;
    }
  }

  private final ScheduleSettings settings;
  private final int step;

  /**
   * @param step 1 歩に読む行数
   */
  Schedule(ScheduleSettings settings, int step) {
    this.settings = settings;
    this.step = step;
  }

  /**
   * 次の区間。
   *
   * @param published 既に公開した方策の数。学ぶ前の重みは数えない
   * @param start 始まりの行数
   */
  Phase next(int published, long start) {
    boolean cycle = start >= settings.first();
    long end = start + (cycle ? cycle(start) : steps(published));
    if (settings.until() > start) end = Math.min(end, settings.until());
    return new Phase(start, end, cycle ? settings.cooling() : settings.tail(), cycle);
  }

  private long steps(int published) {
    int last = settings.steps().size() - 1;
    return (long) settings.steps().get(Math.min(published, last)) * step;
  }

  private long cycle(long start) {
    double span = Math.max(settings.span(), settings.share() * start);
    return Math.max(step, (long) Math.min(span, (settings.growth() - 1) * start));
  }

  /** rows 行を読んだ後に続ける歩の数。学習を終える行数までの分で、多くても most。 */
  int steps(long rows, int most) {
    if (settings.until() == 0) return most;
    return Math.clamp(Math.ceilDiv(settings.until() - rows, step), 0, most);
  }

  /** 学習を終える行数を読んだか。 */
  boolean finished(long rows) {
    return settings.until() > 0 && rows >= settings.until();
  }

  /** rows 行を読み終える歩の、学習率の倍率。 */
  double scale(Phase phase, long rows) {
    double grown = Math.max(1, (double) rows / settings.hold());
    return Math.pow(grown, -settings.power()) * Math.pow(settings.floor(), phase.fallen(rows));
  }
}
