package com.epsilon.agent.eval;

import java.util.Objects;

/**
 * リグレッションのアラートの 1 行（run の reports/alarms.jsonl）。同じ名前の行は 1 度だけ書く。
 *
 * @param alarm 行の名前（ジョブの名前と印を : でつないだもの）
 * @param job ジョブの名前
 * @param version 測ったバージョン
 * @param signal アラートの種類
 * @param estimate 決闘の平均と区間。候補が良い向きが正
 * @param handling 扱い
 */
public record Alarm(
    String alarm, String job, int version, Signal signal, Estimate estimate, Handling handling) {

  /** reports の中のファイルの名前。 */
  public static final String FILE = "alarms.jsonl";

  /** アラートの扱い。悪いが続くの印は設定（{@link OnWorseSettings}）の形で決まり、ほかの印はいつも REPORT。 */
  public enum Handling {
    /** 記録に書いて、そのまま続ける。 */
    REPORT,
    /** run の一時停止を要求する。 */
    PAUSE
  }

  public Alarm {
    Objects.requireNonNull(alarm, "alarm");
    Objects.requireNonNull(job, "job");
    Objects.requireNonNull(signal, "signal");
    Objects.requireNonNull(estimate, "estimate");
    Objects.requireNonNull(handling, "handling");
  }

  static Alarm of(String job, int version, Signal signal, Estimate estimate, Handling handling) {
    return new Alarm(job + ":" + signal, job, version, signal, estimate, handling);
  }
}
