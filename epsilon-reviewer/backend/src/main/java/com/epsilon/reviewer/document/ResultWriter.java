package com.epsilon.reviewer.document;

import com.epsilon.mahjong.rules.RankReward;
import com.epsilon.reviewer.json.Json;
import com.epsilon.reviewer.review.EvaluatedDecision;
import com.epsilon.reviewer.view.Step;
import com.epsilon.reviewer.view.TableView;
import com.epsilon.reviewer.view.WinView;
import com.google.gson.JsonObject;
import com.google.gson.stream.JsonWriter;
import java.io.Closeable;
import java.io.IOException;
import java.io.OutputStream;
import java.io.OutputStreamWriter;
import java.io.Writer;
import java.nio.charset.StandardCharsets;

/**
 * 解析結果の文書（protocol/result.ts）をストリームで書く。文書の全体をメモリに作らない。
 *
 * <p>手順は牌譜の順に書き、判断は、それを決めるイベントの直前に書く。手順の位置は、判断を除いて文書の先頭から 0、1、2 …と数える。
 */
public final class ResultWriter implements Closeable {
  public static final int FORMAT = 7;

  private final Writer out;
  private final JsonWriter json;
  private final Double temperature;

  /** 次に書く手順の位置。 */
  private int position;

  private boolean inRound;

  /** 前の手順の局面。 */
  private TableView shown;

  /**
   * @param reward モデルが学んだ最終順位の報酬。モデルが報酬を示していなければ null で、文書には書かない
   * @param temperature 損失から表示の確率を作るときの温度。価値を返さないモデルでは null で、文書には書かない
   */
  public ResultWriter(OutputStream out, ResultMeta meta, RankReward reward, Double temperature)
      throws IOException {
    this.out = new OutputStreamWriter(out, StandardCharsets.UTF_8);
    json = new JsonWriter(this.out);
    this.temperature = temperature;
    JsonObject model = Json.GSON.toJsonTree(meta.model()).getAsJsonObject();
    if (reward != null) model.add("reward", Json.GSON.toJsonTree(reward));
    json.beginObject().name("format").value(meta.format());
    json.name("resultId").value(meta.resultId());
    json.name("createdAt").value(meta.createdAt());
    Json.GSON.toJson(model, json.name("model"));
    Json.GSON.toJson(meta.record(), RecordSummary.class, json.name("record"));
    json.name("rounds").beginArray();
  }

  /** 次に書く手順の位置。 */
  public int position() {
    return position;
  }

  /**
   * 局を書き始め、局の始まりの手順を書く。
   *
   * @param round 局の通し番号
   * @param start 局の始まりの局面
   */
  public void startRound(int round, int honba, int dealer, TableView start) throws IOException {
    endRound();
    json.beginObject().name("roundIndex").value(round);
    json.name("honba").value(honba);
    json.name("dealer").value(dealer);
    json.name("firstEvent").value(position);
    TableJson.table(json.name("start"), start);
    json.name("steps").beginArray();
    inRound = true;
    shown = start;
    step(Step.START_KYOKU, start);
  }

  /** @param table この手順の後の局面 */
  public void step(Step step, TableView table) throws IOException {
    beginStep(step, table);
    json.endObject();
  }

  /** @param table この和了の点を精算した後の局面 */
  public void win(WinView win, TableView table) throws IOException {
    beginStep(new Step(Step.Kind.HORA, win.actor()), table);
    json.name("outcome").beginObject().name("type").value("hora");
    json.name("actor").value(win.actor());
    json.name("target").value(win.target());
    json.name("winningTile").value(win.winningTile());
    Json.GSON.toJson(win.details(), WinView.Details.class, json.name("details"));
    json.endObject().endObject();
  }

  public void draw(TableView table) throws IOException {
    beginStep(Step.RYUKYOKU, table);
    json.name("outcome").beginObject().name("type").value("ryukyoku").endObject();
    json.endObject();
  }

  public void decision(int seat, EvaluatedDecision decision) throws IOException {
    json.beginObject().name("seat").value(seat);
    TableJson.candidates(json, decision);
    json.endObject();
  }

  /** 対局の終わりの手順を書き、文書を最後まで書く。 */
  public void finish() throws IOException {
    step(Step.END_GAME, shown);
    endRound();
    json.endArray();
    if (temperature != null) json.name("temperature").value(temperature);
    json.endObject().flush();
  }

  /** 書き込み先のストリームを閉じる。文書を捨てるときは、finish を呼ばずに閉じてよい。 */
  @Override
  public void close() throws IOException {
    out.close();
  }

  private void beginStep(Step step, TableView table) throws IOException {
    json.beginObject().name("event").value(step.kind().wireName());
    if (step.actor() != Step.NO_ACTOR) json.name("actor").value(step.actor());
    TableJson.delta(json, shown, table);
    shown = table;
    position++;
  }

  private void endRound() throws IOException {
    if (inRound) json.endArray().endObject();
    inRound = false;
  }
}
