package com.epsilon.prism.train.collect;

import com.epsilon.grp.train.GameCohort;
import com.epsilon.grp.train.GameRecord;
import com.epsilon.grp.train.GameRecordCodec;
import com.epsilon.prism.train.compare.CohortFile;
import com.epsilon.prism.train.run.TrainingRun;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

/** 終わった比較と半荘をまとめて書く。端数は、比較は次の組に含め、半荘は停止時に書く。 */
final class CollectionFiles {

  /** 局が終わった後に選ぶ見積もりを、比較を何回書くごとに作り直すか。 */
  private static final int LATE = 4;

  private final TrainingRun run;
  private final Collector.Plan plan;
  private final int starts;
  private final List<GameRecord> games = new ArrayList<>();
  private long cohorts;
  private long records;
  private long flushes;

  /** @param starts この収集側を前に起動した回数 */
  CollectionFiles(TrainingRun run, Collector.Plan plan, int starts) {
    this.run = run;
    this.plan = plan;
    this.starts = starts;
  }

  /**
   * 比較は、合わせて 1 組分たまった時に全て書く。
   *
   * @param version 半荘の記録に付ける、打っている方策の番号
   * @param last 停止する時か。たまっている分を全て書く
   */
  void flush(List<Member> members, int version, boolean last) throws IOException {
    for (var member : members) games.addAll(member.progress.finished());
    writeGames(version, last);
    int count = members.stream().mapToInt(member -> member.progress.size()).sum();
    if (count == 0 || !last && count < plan.cohort()) return;
    var done = new ArrayList<Collected>(count);
    for (var member : members) done.addAll(member.progress.drain());
    writeComparisons(done);
    if (!last) learn(members, done);
  }

  private void writeGames(int version, boolean last) throws IOException {
    int from = 0;
    while (games.size() - from >= plan.games() || last && from < games.size()) {
      int to = Math.min(from + plan.games(), games.size());
      var cohort = new GameCohort(plan.variant(), version, games.subList(from, to));
      GameRecordCodec.write(run.games().next(plan.index(), starts, records++), cohort);
      from = to;
    }
    games.subList(0, from).clear();
  }

  /** 書き出しが滞ってたまった分も、同じくらいの大きさの組に分ける。 */
  private void writeComparisons(List<Collected> done) throws IOException {
    var rows = done.stream().map(Collected::comparison).toList();
    int parts = Math.max(1, rows.size() / plan.cohort());
    for (int part = 0; part < parts; part++) {
      int from = (int) ((long) rows.size() * part / parts);
      int to = (int) ((long) rows.size() * (part + 1) / parts);
      var file = run.comparisons().next(plan.index(), starts, cohorts++);
      CohortFile.write(file, plan.variant().seats(), rows.subList(from, to));
    }
  }

  /** 次に比べる局面を選ぶ見積もりを、書き終えた比較で更新する。 */
  private void learn(List<Member> members, List<Collected> done) {
    var settings = plan.settings().worth();
    if (settings.offer() == 1 && settings.trust() == 0) return;
    var sampler = members.getFirst().progress.sampler;
    sampler.learn(done);
    if (settings.offer() > 1 && flushes++ % LATE == 0) {
      var late = sampler.late();
      for (var member : members) member.progress.late = late;
    }
  }
}
