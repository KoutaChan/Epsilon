package com.epsilon.agent.eval;

import com.epsilon.agent.policy.Series;
import com.epsilon.agent.settings.InvalidSetting;
import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Presence;
import com.epsilon.agent.settings.Range;
import com.epsilon.agent.settings.UsedBy;
import com.epsilon.mahjong.engine.DrawOrder;
import java.nio.file.Path;
import java.util.Objects;

/**
 * 評価の卓 1 つの設定。王者を替える卓は、判定が「良い」のときに打つ確かめの卓を書ける。確かめの卓は幅を書き、
 * その決まりは {@link EvaluationSettings} が確かめる。
 *
 * @param opponent 相手
 * @param seating 席の決め方
 * @param draws 局のツモの順
 * @param wallSet 牌山の集め方
 * @param walls 牌山の数。途中で止まりうる止め方では上限
 * @param stop 止め方
 * @param score 判定に使う量
 * @param confirm 「良い」のときに打つ確かめの卓の名前（王者を替える卓だけ。無ければ確かめずに昇格させる）
 * @param confirmMargin 確かめの卓の幅（判定に使う量の単位）。候補 − 王者の対の差の区間の下端が、この幅にマイナスを付けた値を上回れば昇格させる
 *     （確かめの卓だけ。ほかの卓では null）
 * @param every 測るバージョンの間隔（0 なら定期的には測らない）
 * @param from 測る最初のバージョン
 */
@UsedBy(interval = "every", caller = "confirm")
public record TableSpec(
    @Key(
            doc = "相手（heuristic、nano:絶対パス、major:絶対パス、prism:絶対パス、champion）",
            presence = Presence.REQUIRED)
        String opponent,
    @Key(doc = "席の決め方", presence = Presence.REQUIRED) SeatingSettings seating,
    @Key(doc = "局のツモの順", presence = Presence.REQUIRED) DrawOrder draws,
    @Key(doc = "牌山の集め方", presence = Presence.REQUIRED) WallSet wallSet,
    @Key(doc = "牌山の数（途中で止まりうる止め方では上限）", presence = Presence.REQUIRED) @Range(min = 2) int walls,
    @Key(doc = "止め方", presence = Presence.REQUIRED) StopSettings stop,
    @Key(doc = "判定に使う量", presence = Presence.REQUIRED) Score score,
    @Key(doc = "「良い」のときに打つ確かめの卓（王者を替える卓だけに書く）", presence = Presence.ABSENT) String confirm,
    @Key(
            doc = "確かめの卓の幅（候補 − 王者の対の差の区間の下端が、この幅にマイナスを付けた値を上回れば昇格させる。確かめの卓だけに書く）",
            presence = Presence.ABSENT)
        @Range(min = 0)
        Double confirmMargin,
    @Key(doc = "測るバージョンの間隔（0 なら定期的には測らない）", presence = Presence.REQUIRED) @Range(min = 0) int every,
    @Key(doc = "測る最初のバージョン", presence = Presence.REQUIRED) @Range(min = 0) int from) {

  /** 判定の時点の数の上限。 */
  public static final int MAX_LOOKS = 32;

  public TableSpec {
    Objects.requireNonNull(opponent, "opponent");
    Objects.requireNonNull(seating, "seating");
    Objects.requireNonNull(draws, "draws");
    Objects.requireNonNull(wallSet, "wallSet");
    Objects.requireNonNull(stop, "stop");
    Objects.requireNonNull(score, "score");
    Path path = checkpoint(opponent);
    if (path != null && !path.isAbsolute()) {
      throw new InvalidSetting("opponent", "expected an absolute checkpoint path: " + opponent);
    }
    if (stop instanceof StopSettings.Test && wallSet != WallSet.FRESH) {
      throw new InvalidSetting("wallSet", "a TEST table plays fresh walls for every job");
    }
    if (stop.promote() && !opponent.equals("champion")) {
      throw new InvalidSetting(
          "opponent", "a table that promotes plays the champion, not " + opponent);
    }
    int checkEvery = stop.checkEvery();
    if (checkEvery > 0) {
      if (walls % checkEvery != 0) {
        throw new InvalidSetting(
            "walls", "walls " + walls + " is not a multiple of checkEvery " + checkEvery);
      }
      if (walls / checkEvery > MAX_LOOKS) {
        throw new InvalidSetting(
            "walls",
            "walls " + walls + " / checkEvery " + checkEvery + " exceeds " + MAX_LOOKS + " looks");
      }
    }
    if (score == Score.RANK && stop instanceof StopSettings.Test test && test.evenMargin() > 0.5) {
      throw new InvalidSetting(
          "stop.evenMargin", "a rank margin must not exceed 0.5: " + test.evenMargin());
    }
    if (confirm != null && !stop.promote()) {
      throw new InvalidSetting(
          "confirm", "only a table that promotes the champion names a confirm table");
    }
    if (score == Score.RANK && confirmMargin != null && confirmMargin > 0.5) {
      throw new InvalidSetting(
          "confirmMargin", "a rank margin must not exceed 0.5: " + confirmMargin);
    }
  }

  /** 相手のチェックポイント。王者とルールベースの打ち手なら null。 */
  public static Path checkpoint(String opponent) {
    if (opponent.equals("champion")) return null;
    try {
      return Series.parse(opponent).checkpoint();
    } catch (IllegalArgumentException invalid) {
      throw new InvalidSetting("opponent", invalid.getMessage());
    }
  }

  /**
   * @param version バージョン
   * @return このバージョンを定期的に測るか（間隔が正で、最初のバージョン以後にある間隔の倍数のバージョンなら測る）
   */
  public boolean scheduled(int version) {
    return every > 0 && version >= Math.max(from, 1) && version % every == 0;
  }
}
