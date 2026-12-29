package com.epsilon.reviewer.scenario;

import com.epsilon.reviewer.document.TableJson;
import com.epsilon.reviewer.json.Json;
import com.epsilon.reviewer.review.EvaluatedDecision;
import com.epsilon.reviewer.view.TableView;
import com.google.gson.TypeAdapter;
import com.google.gson.annotations.JsonAdapter;
import com.google.gson.stream.JsonReader;
import com.google.gson.stream.JsonWriter;
import java.io.IOException;
import java.util.List;

/**
 * もしもの評価の結果。
 *
 * @param decision 評価した判断。牌譜の手がまだ合法なら、それを選んだ手とする
 * @param temperature 評価したモデルの表示の温度。価値を返さないモデルでは null
 * @param table 鳴いた後の局面。鳴かないときは null（画面が変更から局面を作る）
 * @param warnings 変更のために変わった状況。鳴く前の、判断の時点で比べる
 */
@JsonAdapter(ScenarioAnswer.Writer.class)
public record ScenarioAnswer(
    EvaluatedDecision decision,
    Double temperature,
    TableView table,
    List<ScenarioWarning> warnings) {
  /** 解析の判断と同じ形（protocol/result.ts の CandidateSet）に、温度・局面・変わった状況を足して書く。 */
  static final class Writer extends TypeAdapter<ScenarioAnswer> {
    @Override
    public void write(JsonWriter json, ScenarioAnswer answer) throws IOException {
      json.beginObject();
      TableJson.candidates(json, answer.decision);
      if (answer.temperature != null) json.name("temperature").value(answer.temperature);
      json.name("warnings").beginArray();
      for (ScenarioWarning warning : answer.warnings)
        Json.GSON.toJson(warning, ScenarioWarning.class, json);
      json.endArray();
      if (answer.table != null) {
        json.name("table");
        boolean nulls = json.getSerializeNulls();
        json.setSerializeNulls(true);
        TableJson.table(json, answer.table);
        json.setSerializeNulls(nulls);
      }
      json.endObject();
    }

    @Override
    public ScenarioAnswer read(JsonReader json) {
      throw new UnsupportedOperationException("Scenario answers are only written.");
    }
  }
}
