package com.epsilon.prism.train.learn;

import java.util.List;
import java.util.Locale;
import java.util.stream.Collectors;

/**
 * 前に読んでからの、更新前の成績。並べた全てのネットワークを合わせる。
 *
 * @param fresh 初めて読んだ比較
 * @param reused 読み直した比較
 * @param finish 終わり方の問いごとの交差エントロピー。選び方を補正した重みで平均する
 */
public record Report(Scores fresh, Scores reused, List<Double> finish) {
  public Report {
    finish = List.copyOf(finish);
  }

  /**
   * 比較の数と、比較 1 件あたりの成績。
   *
   * @param objective 手の価値の目的関数。大きいほどよい
   * @param ranks 最終順位の交差エントロピー
   * @param gain 本筋の手を価値の最大の手に選び直した時の効用の増分
   */
  public record Scores(long rows, double objective, double ranks, double gain) {
    private String text() {
      return String.format(Locale.ROOT, "%d/%.5f/%.5f/%.5f", rows, objective, ranks, gain);
    }
  }

  /** 比較の数・価値の目的関数・順位の損失・選び直しの得と、終わり方の損失を 1 行にする。 */
  public String describe() {
    String losses =
        finish.stream()
            .map(x -> String.format(Locale.ROOT, "%.5f", x))
            .collect(Collectors.joining("/"));
    return "fresh=" + fresh.text() + " reused=" + reused.text() + " finish=" + losses;
  }
}
