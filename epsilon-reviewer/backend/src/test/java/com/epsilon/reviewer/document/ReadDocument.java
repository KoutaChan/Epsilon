package com.epsilon.reviewer.document;

import com.epsilon.mahjong.action.Action;
import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.analysis.Analysis;
import com.epsilon.reviewer.analysis.Progress;
import com.epsilon.reviewer.record.LoadedRecord;
import com.epsilon.reviewer.review.ReviewModel;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Executor;

/**
 * 差分を順に当てて読んだ、解析結果の文書。
 *
 * @param steps 全ての局の手順と判断（文書の順）
 */
public record ReadDocument(JsonObject json, List<Step> steps) {
  public static final ResultMeta META =
      new ResultMeta(
          ResultWriter.FORMAT,
          "00000000-0000-4000-8000-000000000000",
          "0".repeat(64),
          "2026-11-04T00:00:00Z",
          new ModelInfo("test", "r1", "Test", "1"),
          new RecordSummary("mjai", List.of("A", "B"), List.of(0, 0), 1));

  /**
   * 手順か判断 1 つ。
   *
   * @param round 局の番号（文書の何番目か）
   * @param position 手順の位置。判断では、次の手順の位置
   * @param table 手順の後の局面。判断では、判断の時点の局面
   */
  public record Step(int round, int position, JsonObject json, JsonObject table) {
    public boolean decision() {
      return json.has("seat");
    }

    public int seat() {
      return json.get("seat").getAsInt();
    }

    /** 手順の種類。 */
    public String event() {
      return json.get("event").getAsString();
    }

    /** 候補の行動（良い順）。 */
    public List<Action> actions() {
      return json.getAsJsonArray("candidates").asList().stream()
          .map(row -> Action.of(row.getAsJsonArray().get(0).getAsInt()))
          .toList();
    }

    /** 候補の値（良い順）。 */
    public List<Float> values() {
      return json.getAsJsonArray("candidates").asList().stream()
          .map(row -> row.getAsJsonArray().get(1).getAsFloat())
          .toList();
    }

    /** 牌譜で選んだ候補の位置。無ければ -1。 */
    public int chosen() {
      return json.has("chosen") ? json.get("chosen").getAsInt() : -1;
    }
  }

  /** 牌譜を解析して、できた文書を読む。 */
  public static ReadDocument analyze(LoadedRecord record, ReviewModel model) {
    return analyze(record, model, Runnable::run, percent -> {});
  }

  /** @param evaluators 判断を評価するスレッド。{@code Runnable::run} なら、頼んだ所で判断の順に評価する */
  public static ReadDocument analyze(
      LoadedRecord record, ReviewModel model, Executor evaluators, Progress progress) {
    var out = new ByteArrayOutputStream();
    try (var writer = new ResultWriter(out, META, null, model.temperature())) {
      Analysis.run(record, model, evaluators, progress, writer);
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    }
    return read(out.toByteArray());
  }

  public static ReadDocument read(byte[] utf8) {
    JsonObject json = TestReviewer.json(utf8);
    List<Step> steps = new ArrayList<>();
    JsonArray rounds = json.getAsJsonArray("rounds");
    for (int index = 0; index < rounds.size(); index++) {
      JsonObject round = rounds.get(index).getAsJsonObject();
      int position = round.get("firstEvent").getAsInt();
      JsonObject table = round.getAsJsonObject("start");
      for (JsonElement element : round.getAsJsonArray("steps")) {
        JsonObject step = element.getAsJsonObject();
        if (step.has("delta")) {
          table = table.deepCopy();
          change(table, step.getAsJsonObject("delta"));
        }
        steps.add(new Step(index, position, step, table));
        if (step.has("event")) position++;
      }
    }
    return new ReadDocument(json, steps);
  }

  public List<Step> decisions() {
    return steps.stream().filter(Step::decision).toList();
  }

  /** 差分に書かれたフィールドを書き換える。配列は、席ごとの差分の並びか、1 か所の置き換え [位置, 消す数, ...値]。 */
  private static void change(JsonObject state, JsonObject delta) {
    for (Map.Entry<String, JsonElement> field : delta.entrySet())
      if (field.getKey().equals("players"))
        for (JsonElement element : field.getValue().getAsJsonArray()) {
          JsonObject player = element.getAsJsonObject();
          int seat = player.remove("seat").getAsInt();
          change(state.getAsJsonArray("players").get(seat).getAsJsonObject(), player);
        }
      else if (field.getValue().isJsonArray())
        splice(state.getAsJsonArray(field.getKey()), field.getValue().getAsJsonArray());
      else state.add(field.getKey(), field.getValue());
  }

  private static void splice(JsonArray values, JsonArray splice) {
    List<JsonElement> list = values.asList();
    int start = splice.get(0).getAsInt();
    list.subList(start, start + splice.get(1).getAsInt()).clear();
    list.addAll(start, splice.asList().subList(2, splice.size()));
  }
}
