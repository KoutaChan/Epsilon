package com.epsilon.reviewer.api;

import com.epsilon.agent.settings.Change;
import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Range;
import com.epsilon.reviewer.analysis.AnalysisSettings;

/**
 * Reviewer 全体の設定。HTTP サーバとデスクトップのエンジンが読む。コマンドの引数は、コマンドと同じ名前のセクション（{@code [serve]} と
 * {@code [engine]}）にも書ける。
 *
 * @param server モデルと HTTP サーバの上限
 * @param analysis 解析ジョブの設定
 */
public record ReviewerSettings(
    @Key(doc = "モデルと HTTP サーバの上限", change = Change.MACHINE) Server server,
    @Key(doc = "解析ジョブの設定", change = Change.MACHINE) AnalysisSettings analysis) {

  /**
   * モデルと HTTP サーバの上限。
   *
   * @param maxOpenModels 使い終えた後も開いたままにするモデルの数。使っているモデルは、この数を超えても開く
   * @param requestSeconds リクエストを読み終えるまでの制限時間（秒）。JDK の HTTP サーバが最初に作られるときに読む
   * @param responseSeconds 応答を書き終えるまでの制限時間（秒）。JDK の HTTP サーバが最初に作られるときに読む
   * @param maxConnections 同時接続数の上限。要求の間に開いたままの接続も数え、超えた接続はすぐに閉じる。JDK の HTTP サーバが最初に
   *     作られるときに読む
   */
  public record Server(
      @Key(doc = "使い終えた後も開いたままにするモデルの数。使っているモデルは、この数を超えても開く", value = "2") @Range(min = 1)
          int maxOpenModels,
      @Key(doc = "リクエストを読み終えるまでの制限時間（秒）", value = "60") @Range(min = 1) int requestSeconds,
      @Key(doc = "応答を書き終えるまでの制限時間（秒）", value = "120") @Range(min = 1) int responseSeconds,
      @Key(doc = "同時接続数の上限（開いたままの接続も数える）", value = "512") @Range(min = 1) int maxConnections) {}
}
