package com.epsilon.reviewer.scenario;

import com.epsilon.mahjong.record.TileCopies;
import com.epsilon.mahjong.tile.Face;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.reviewer.error.ReviewerException;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * 確かめ終わった変更。替える牌は、表示の位置でなく物理牌で持つので、北抜きを増減して手順の位置がずれても、そのまま当てられる。
 *
 * @param opening 点・本場・供託を変えた、局の始めの卓
 * @param replacements 替える牌（変更の順）
 * @param tsumogiri 印を替える打牌の物理牌と、新しいツモ切りの印
 * @param nukiChange 席ごとの北抜きを増やす数。減らすなら負
 */
record EditPlan(
    SeatRound.Opening opening,
    List<Replacement> replacements,
    Map<Integer, Boolean> tsumogiri,
    List<Integer> nukiChange) {
  private static final Face NORTH = Face.of(Tiles.PEI, false);

  /**
   * 替える牌 1 枚。
   *
   * @param name 変更のフィールドのパス
   * @param tile 今の物理牌
   * @param face 新しい牌
   */
  record Replacement(String name, int tile, Face face) {}

  /**
   * 北抜きの数のほかの変更を、全て当てる。新しい牌の物理牌は、替える牌を全て空けてから割り当てる。
   *
   * @param round 判断までの記録。北抜きを増減した後でもよい
   * @throws ReviewerException invalid_edit（見えている牌が、牌の集合にある枚数を超える）
   */
  SeatRound apply(SeatRound round) {
    TileCopies copies = round.seenCopies();
    for (Replacement replacement : replacements) copies.release(replacement.tile);
    Map<Integer, Integer> tiles = new HashMap<>();
    for (Replacement replacement : replacements)
      tiles.put(replacement.tile, unseen(round, copies, replacement.face, replacement.name));
    return round.withOpening(opening).withTsumogiri(tsumogiri).withTiles(tiles);
  }

  /**
   * その席が新しく抜く北の物理牌を選ぶ。
   *
   * @throws ReviewerException invalid_edit（北が 4 枚とも見えている）
   */
  static int unseenNorth(SeatRound round, int seat) {
    return unseen(round, round.seenCopies(), NORTH, "edits.nuki[" + seat + "]");
  }

  private static int unseen(SeatRound round, TileCopies copies, Face face, String name) {
    try {
      return copies.reveal(face);
    } catch (IllegalArgumentException none) {
      throw ScenarioEdits.invalid(
          name
              + ": more copies of "
              + face.mjai()
              + " would be visible than the "
              + TileCopies.copies(round.variant(), face)
              + " in the set.");
    }
  }
}
