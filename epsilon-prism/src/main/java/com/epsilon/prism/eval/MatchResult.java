package com.epsilon.prism.eval;

import com.epsilon.agent.eval.PlayStats;
import com.epsilon.mahjong.rules.RuleFlag;
import java.util.Locale;

/**
 * 対戦の成績。
 *
 * @param rank 平均順位の差（候補 − 相手。負なら候補の方が上の順位）
 * @param points 順位の点の平均の差（候補 − 相手）。順位の点を決めていなければ null
 */
public record MatchResult(MatchPlan plan, Side candidate, Side opponent, Gap rank, Gap points) {

  private static final String[] PLACES = {"1st", "2nd", "3rd", "4th"};

  /**
   * 1 つの打ち手の成績。
   *
   * @param rank 平均順位（1 が 1 位）
   * @param points 順位の点の平均。順位の点を決めていなければ 0
   * @param places 順位ごとの割合
   * @param play 1 局あたりの和了・放銃・立直・副露・北抜きの率
   */
  public record Side(double rank, double points, double[] places, PlayStats.Rates play) {}

  /**
   * 候補 − 相手。
   *
   * @param mean 牌山ごとの差の平均
   * @param error 平均の標準誤差
   */
  public record Gap(double mean, double error) {}

  /** 打った半荘の数。 */
  public long games() {
    return (long) plan.walls() * plan.gamesPerWall();
  }

  /** 候補・相手・差の 3 列の表。 */
  public String table() {
    var table = new StringBuilder();
    row(table, "", "candidate", "opponent", "difference");
    measured(table, "mean rank", 4, candidate.rank, opponent.rank, rank);
    if (points != null) {
      measured(table, "mean points", 2, candidate.points, opponent.points, points);
    }
    for (int place = 0; place < candidate.places.length; place++) {
      share(table, PLACES[place], candidate.places[place], opponent.places[place]);
    }
    share(table, "win", candidate.play.win(), opponent.play.win());
    share(table, "deal-in", candidate.play.dealIn(), opponent.play.dealIn());
    share(table, "riichi", candidate.play.riichi(), opponent.play.riichi());
    share(table, "open hand", candidate.play.open(), opponent.play.open());
    if (plan.variant().has(RuleFlag.NUKI)) {
      double first = candidate.play.nuki(), second = opponent.play.nuki();
      row(
          table,
          "nuki / hand",
          text("%.3f", first),
          text("%.3f", second),
          text("%+.3f", first - second));
    }
    return table.toString();
  }

  private static void measured(
      StringBuilder table, String name, int digits, double first, double second, Gap gap) {
    String plain = "%." + digits + "f";
    row(
        table,
        name,
        text(plain, first),
        text(plain, second),
        text("%+." + digits + "f ± " + plain, gap.mean, gap.error));
  }

  private static void share(StringBuilder table, String name, double first, double second) {
    row(
        table,
        name,
        text("%.2f%%", 100 * first),
        text("%.2f%%", 100 * second),
        text("%+.2f%%", 100 * (first - second)));
  }

  private static void row(
      StringBuilder table, String name, String first, String second, String difference) {
    table.append(text("%-12s %10s %10s  %s", name, first, second, difference).stripTrailing());
    table.append(System.lineSeparator());
  }

  private static String text(String format, Object... values) {
    return String.format(Locale.ROOT, format, values);
  }
}
