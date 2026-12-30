package com.epsilon.reviewer.scenario;

import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import java.util.List;

/**
 * 判断の局面に加える変更。牌は判断の時点の表示での位置で指し、数は判断の時点の値で書く。省いた項目は変えない（リストは空、数は null）。
 *
 * @param scores 席ごとの持ち点
 * @param nuki 席ごとの抜いた北の数
 */
public record ScenarioEdits(
    List<River> rivers,
    List<Dora> dora,
    List<Hand> hand,
    List<Integer> scores,
    Integer honba,
    Integer kyotaku,
    List<Integer> nuki) {
  public static final ScenarioEdits NONE =
      new ScenarioEdits(null, null, null, null, null, null, null);

  public ScenarioEdits {
    rivers = given(rivers);
    dora = given(dora);
    hand = given(hand);
    scores = given(scores);
    nuki = given(nuki);
  }

  /** 正しくない変更を断る例外。メッセージは、変更したフィールドのパスで始める。 */
  static ReviewerException invalid(String message) {
    return new ReviewerException(ErrorCode.INVALID_EDIT, message);
  }

  private static <T> List<T> given(List<T> edits) {
    return edits == null ? List.of() : edits;
  }

  /**
   * 河の牌を 1 枚変える。
   *
   * @param index 河の何番目か（鳴かれた牌も数える）
   * @param tsumogiri 変えた後の印。判断する席の打牌では、記録と同じ値にする
   */
  public record River(int seat, int index, String tile, boolean tsumogiri) {}

  /**
   * めくられているドラ表示牌を 1 枚変える。
   *
   * @param index めくった順の何番目か。0 は局の始めの表示牌
   */
  public record Dora(int index, String tile) {}

  /**
   * 判断する席の手牌を 1 枚変える。
   *
   * @param index 手牌の何番目か。手牌の枚数と同じ値ならツモ牌
   */
  public record Hand(int index, String tile) {}
}
