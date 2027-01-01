package com.epsilon.agent.eval;

import com.epsilon.agent.settings.Change;
import com.epsilon.agent.settings.InvalidSetting;
import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.RetiredKeys;
import java.util.Collections;
import java.util.Map;
import java.util.Objects;
import java.util.SortedMap;
import java.util.TreeMap;
import java.util.regex.Pattern;

/**
 * 王者との決闘と確かめの卓の設定。卓を書かなければ何も測らない。設定の変更は次に公開するバージョンから効く。
 *
 * <p>王者を替える卓が書いた確かめの卓は、全てのバージョンで同じ牌山を全て打ち（止め方は固定）、呼ぶ卓と同じ量で判定し、予定では打たない（間隔は
 * 0）。相手は系譜の外の凍結した打ち手（ルールベースの打ち手かチェックポイント）で、学習の相手に入らない。幅は確かめの卓にだけ書く。
 *
 * @param onWorse 王者との決闘で「悪い」が続いたときの扱い
 * @param tables 名前ごとの卓（名前の順）
 */
@RetiredKeys(
    value = {"alarmZ", "dropMargin"},
    unsupported = "anchor")
public record EvaluationSettings(
    @Key(doc = "王者との決闘で「悪い」が続いたときの扱い", value = "REPORT", change = Change.SCHEDULE)
        OnWorseSettings onWorse,
    @Key(doc = "名前ごとの卓", change = Change.SCHEDULE) Map<String, TableSpec> tables) {

  private static final Pattern NAME = Pattern.compile("[A-Za-z0-9]+");

  public EvaluationSettings {
    Objects.requireNonNull(onWorse, "onWorse");
    tables = Collections.unmodifiableSortedMap(new TreeMap<>(tables));
    for (String name : tables.keySet()) {
      if (!NAME.matcher(name).matches()) {
        throw new InvalidSetting("tables", "table names are alphanumeric, not " + name);
      }
    }
    long promoting = tables.values().stream().filter(table -> table.stop().promote()).count();
    if (promoting > 1) {
      throw new InvalidSetting(
          "tables", "at most one table promotes the champion, not " + promoting);
    }
    for (Map.Entry<String, TableSpec> entry : tables.entrySet()) {
      String confirm = entry.getValue().confirm();
      if (confirm != null) {
        requireConfirm(entry.getKey(), entry.getValue(), confirm, tables.get(confirm));
      }
    }
    for (Map.Entry<String, TableSpec> entry : tables.entrySet()) {
      boolean named =
          tables.values().stream().anyMatch(table -> entry.getKey().equals(table.confirm()));
      if (named != (entry.getValue().confirmMargin() != null)) {
        throw new InvalidSetting(
            "tables." + entry.getKey() + ".confirmMargin",
            named
                ? "a confirm table needs a confirmMargin"
                : "only a confirm table has a confirmMargin");
      }
    }
  }

  /** このバージョンに予定した全ての卓を名前の順に返す。 */
  public SortedMap<String, TableSpec> scheduled(int version) {
    SortedMap<String, TableSpec> scheduled = new TreeMap<>();
    for (Map.Entry<String, TableSpec> entry : tables.entrySet()) {
      TableSpec table = entry.getValue();
      if (table.scheduled(version)) {
        scheduled.put(entry.getKey(), table);
      }
    }
    return scheduled;
  }

  /**
   * 確かめの卓の決まりを確かめる。
   *
   * @param caller 確かめの卓を書いた卓の名前
   * @param calling 確かめの卓を書いた卓
   * @param name 確かめの卓の名前
   * @param table 確かめの卓（その名前の卓が無ければ null）
   */
  private static void requireConfirm(
      String caller, TableSpec calling, String name, TableSpec table) {
    if (table == null) {
      throw new InvalidSetting("tables." + caller + ".confirm", "no table is named " + name);
    }
    String path = "tables." + name + ".";
    if (table.wallSet() != WallSet.FIXED) {
      throw new InvalidSetting(
          path + "wallSet", "a confirm table plays the same walls for every version");
    }
    if (!(table.stop() instanceof StopSettings.Fixed)) {
      throw new InvalidSetting(
          path + "stop", "a confirm table plays all its walls, so it stops FIXED");
    }
    if (table.score() != calling.score()) {
      throw new InvalidSetting(
          path + "score",
          "a confirm table scores "
              + calling.score()
              + " like the table "
              + caller
              + " that calls it, not "
              + table.score());
    }
    if (table.every() != 0) {
      throw new InvalidSetting(
          path + "every",
          "a confirm table plays only when a duel calls it, so every is 0, not " + table.every());
    }
    if (table.opponent().equals("champion")) {
      throw new InvalidSetting(
          path + "opponent",
          "a confirm table plays a frozen player outside the lineage (heuristic or a checkpoint),"
              + " not "
              + table.opponent());
    }
  }
}
