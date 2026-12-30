package com.epsilon.reviewer.document;

import com.epsilon.reviewer.review.Candidate;
import com.epsilon.reviewer.review.EvaluatedDecision;
import com.epsilon.reviewer.view.MeldView;
import com.epsilon.reviewer.view.PlayerState;
import com.epsilon.reviewer.view.RiverTile;
import com.epsilon.reviewer.view.TableView;
import com.google.gson.stream.JsonWriter;
import java.io.IOException;
import java.util.List;
import java.util.Objects;

/**
 * 局面と候補の JSON（protocol/result.ts の TableView・StateDelta・CandidateSet）。文書でも、もしもの答えでも同じ形で書く。渡す JsonWriter は
 * null も書く設定にしておくこと（ツモ牌が無いことを null で表す）。
 */
public final class TableJson {
  private TableJson() {}

  public static void table(JsonWriter json, TableView table) throws IOException {
    json.beginObject();
    array(json.name("players"), table.players(), TableJson::player);
    array(json.name("dora"), table.dora(), JsonWriter::value);
    json.name("honba").value(table.honba());
    json.name("kyotaku").value(table.kyotaku());
    json.name("remaining").value(table.remaining());
    json.name("activeSeat").value(table.activeSeat());
    json.endObject();
  }

  /** 前の局面と変わった所だけを delta のフィールドに書く。変わっていなければ何も書かない。 */
  static void delta(JsonWriter json, TableView before, TableView after) throws IOException {
    if (before.equals(after)) return;
    json.name("delta").beginObject();
    if (!before.players().equals(after.players())) {
      json.name("players").beginArray();
      for (int seat = 0; seat < after.players().size(); seat++)
        player(json, seat, before.players().get(seat), after.players().get(seat));
      json.endArray();
    }
    splice(json, "dora", before.dora(), after.dora(), JsonWriter::value);
    changed(json, "honba", before.honba(), after.honba());
    changed(json, "kyotaku", before.kyotaku(), after.kyotaku());
    changed(json, "remaining", before.remaining(), after.remaining());
    changed(json, "activeSeat", before.activeSeat(), after.activeSeat());
    json.endObject();
  }

  /**
   * 候補を [行動の番号, 値] か、鳴きと槓なら [行動の番号, 値, 牌] で書く。値は float32 を最短の十進で書き、丸めない。
   *
   * <p>chosen は、牌譜に無い判断では書かない。
   */
  public static void candidates(JsonWriter json, EvaluatedDecision decision) throws IOException {
    json.name("candidates").beginArray();
    for (Candidate candidate : decision.candidates()) {
      json.beginArray().value(candidate.actionId()).value(candidate.value());
      if (candidate.tiles() != null) array(json, candidate.tiles(), JsonWriter::value);
      json.endArray();
    }
    json.endArray();
    if (decision.chosen() >= 0) json.name("chosen").value(decision.chosen());
  }

  private static void player(JsonWriter json, PlayerState player) throws IOException {
    json.beginObject();
    json.name("score").value(player.score());
    json.name("riichi").value(player.riichi());
    array(json.name("hand"), player.hand(), JsonWriter::value);
    json.name("draw").value(player.draw());
    array(json.name("river"), player.river(), TableJson::riverTile);
    array(json.name("melds"), player.melds(), TableJson::meld);
    json.name("nuki").value(player.nuki());
    json.endObject();
  }

  private static void player(JsonWriter json, int seat, PlayerState before, PlayerState after)
      throws IOException {
    if (before.equals(after)) return;
    json.beginObject().name("seat").value(seat);
    changed(json, "score", before.score(), after.score());
    if (before.riichi() != after.riichi()) json.name("riichi").value(after.riichi());
    splice(json, "hand", before.hand(), after.hand(), JsonWriter::value);
    if (!Objects.equals(before.draw(), after.draw())) json.name("draw").value(after.draw());
    splice(json, "river", before.river(), after.river(), TableJson::riverTile);
    splice(json, "melds", before.melds(), after.melds(), TableJson::meld);
    changed(json, "nuki", before.nuki(), after.nuki());
    json.endObject();
  }

  /** 牌の印は、真のものだけを書く。 */
  private static void riverTile(JsonWriter json, RiverTile tile) throws IOException {
    json.beginObject().name("tile").value(tile.tile());
    if (tile.tsumogiri()) json.name("tsumogiri").value(true);
    if (tile.riichi()) json.name("riichi").value(true);
    if (tile.called()) json.name("called").value(true);
    json.endObject();
  }

  private static void meld(JsonWriter json, MeldView meld) throws IOException {
    json.beginObject().name("type").value(meld.type());
    array(json.name("tiles"), meld.tiles(), JsonWriter::value);
    json.name("from").value(meld.from());
    json.name("calledIndex").value(meld.calledIndex());
    json.name("addedIndex").value(meld.addedIndex());
    json.endObject();
  }

  private static void changed(JsonWriter json, String name, int before, int after)
      throws IOException {
    if (before != after) json.name(name).value(after);
  }

  /** 配列の違いを、前後の同じ部分を除いた 1 か所の置き換え [位置, 消す数, ...値] で書く。 */
  private static <T> void splice(
      JsonWriter json, String name, List<T> before, List<T> after, Element<T> element)
      throws IOException {
    if (before.equals(after)) return;
    int shorter = Math.min(before.size(), after.size());
    int prefix = 0;
    while (prefix < shorter && before.get(prefix).equals(after.get(prefix))) prefix++;
    int suffix = 0;
    while (suffix < shorter - prefix
        && before.get(before.size() - 1 - suffix).equals(after.get(after.size() - 1 - suffix)))
      suffix++;
    json.name(name).beginArray().value(prefix).value(before.size() - prefix - suffix);
    for (T value : after.subList(prefix, after.size() - suffix)) element.write(json, value);
    json.endArray();
  }

  private static <T> void array(JsonWriter json, List<T> values, Element<T> element)
      throws IOException {
    json.beginArray();
    for (T value : values) element.write(json, value);
    json.endArray();
  }

  @FunctionalInterface
  private interface Element<T> {
    void write(JsonWriter json, T value) throws IOException;
  }
}
