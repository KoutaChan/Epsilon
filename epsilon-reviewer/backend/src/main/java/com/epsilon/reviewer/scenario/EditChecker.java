package com.epsilon.reviewer.scenario;

import com.epsilon.mahjong.engine.TurnEvent;
import com.epsilon.mahjong.record.RecordEvent;
import com.epsilon.mahjong.rules.RuleFlag;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.view.PlayerState;
import com.epsilon.reviewer.view.TableView;
import com.epsilon.reviewer.view.TileCode;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** 変更を 1 つずつ判断の局面と突き合わせ、当てられる計画にする。正しくない変更は invalid_edit で断る。 */
final class EditChecker {
  private final SeatRound round;
  private final Variant variant;
  private final TableView table;
  private final PlayerState own;

  /** 判断する席の純手牌のうち、ツモ牌と、もう替えることにした牌を除いた物理牌（手に入った順）。 */
  private final List<Integer> concealed;

  /** 判断する席のツモ牌の物理牌。無ければ {@link TurnEvent#NONE}。 */
  private final int drawn;

  /** 変更した所。 */
  private final Set<List<Object>> edited = new HashSet<>();

  private final List<EditPlan.Replacement> replacements = new ArrayList<>();
  private final Map<Integer, Boolean> tsumogiri = new HashMap<>();

  private EditChecker(LocatedDecision decision) {
    round = decision.round();
    variant = round.variant();
    table = decision.table();
    own = table.players().get(round.seat());
    concealed = new ArrayList<>(decision.held());
    drawn = own.draw() == null ? TurnEvent.NONE : concealed.removeLast();
  }

  /** @throws ReviewerException invalid_edit。席ごとの数が席の数だけ無ければ invalid_request */
  static EditPlan check(LocatedDecision decision, ScenarioEdits edits) {
    var checker = new EditChecker(decision);
    for (int i = 0; i < edits.rivers().size(); i++)
      checker.river("edits.rivers[" + i + "]", edits.rivers().get(i));
    for (int i = 0; i < edits.dora().size(); i++)
      checker.dora("edits.dora[" + i + "]", edits.dora().get(i));
    for (int i = 0; i < edits.hand().size(); i++)
      checker.hand("edits.hand[" + i + "]", edits.hand().get(i));
    return new EditPlan(
        checker.opening(edits),
        checker.replacements,
        checker.tsumogiri,
        checker.nukiChange(edits.nuki()));
  }

  private void river(String name, ScenarioEdits.River edit) {
    require(
        edit.seat() >= 0 && edit.seat() < variant.seats(),
        name,
        "seat must be between 0 and " + (variant.seats() - 1) + ".");
    List<RecordEvent.Discard> river = round.river(edit.seat());
    require(
        edit.index() >= 0 && edit.index() < river.size(),
        name,
        "the river has no tile at this index at the decision.");
    require(
        !table.players().get(edit.seat()).river().get(edit.index()).called(),
        name,
        "a called tile cannot be edited.");
    requireFirst(name, "river", edit.seat(), edit.index());
    RecordEvent.Discard discard = river.get(edit.index());
    replace(name, discard.tile(), edit.tile());
    if (edit.tsumogiri() == discard.tsumogiri()) return;
    require(
        edit.seat() != round.seat(),
        name,
        "a discard of the deciding seat keeps its recorded tsumogiri.");
    tsumogiri.put(discard.tile(), edit.tsumogiri());
  }

  private void dora(String name, ScenarioEdits.Dora edit) {
    List<Integer> indicators = round.indicators();
    require(
        edit.index() >= 0 && edit.index() < indicators.size(),
        name,
        "no dora indicator is revealed at this index at the decision.");
    requireFirst(name, "dora", edit.index());
    replace(name, indicators.get(edit.index()), edit.tile());
  }

  private void hand(String name, ScenarioEdits.Hand edit) {
    require(!own.riichi(), name, "the hand cannot be edited after a riichi declaration.");
    int size = own.hand().size();
    require(
        edit.index() >= 0 && edit.index() < (drawn == TurnEvent.NONE ? size : size + 1),
        name,
        "the hand has no tile at this index at the decision.");
    requireFirst(name, "hand", edit.index());
    int tile = edit.index() == size ? drawn : takeNewest(own.hand().get(edit.index()));
    replace(name, tile, edit.tile());
  }

  /** 同じ牌が手に何枚かあれば、最も後に手に入った物を選ぶ。前の巡目の手牌が、なるべく記録のまま残る。 */
  private int takeNewest(String code) {
    Integer newest =
        concealed.stream()
            .filter(tile -> code(tile).equals(code))
            .reduce((earlier, later) -> later)
            .orElseThrow();
    concealed.remove(newest);
    return newest;
  }

  private void replace(String name, int tile, String code) {
    require(TileCode.isValid(code), name, "invalid tile code " + code + ".");
    if (!code.equals(code(tile)))
      replacements.add(new EditPlan.Replacement(name, tile, TileCode.face(code)));
  }

  /** 点と供託は判断の時点の値で指定されるので、局の始めの値を同じ差だけ動かす。 */
  private SeatRound.Opening opening(ScenarioEdits edits) {
    SeatRound.Opening recorded = round.opening();
    int deposited = table.kyotaku() - recorded.kyotaku();
    return new SeatRound.Opening(
        recorded.round(),
        edits.honba() == null ? recorded.honba() : honba(edits.honba()),
        edits.kyotaku() == null
            ? recorded.kyotaku()
            : kyotaku(edits.kyotaku(), deposited) - deposited,
        edits.scores().isEmpty() ? recorded.scores() : scores(edits.scores()));
  }

  private static int honba(int honba) {
    require(
        honba >= 0 && honba <= ScenarioLimits.MAX_HONBA,
        "edits.honba",
        "honba must be between 0 and " + ScenarioLimits.MAX_HONBA + ".");
    return honba;
  }

  /** @param deposited この局で判断までに出た立直棒の数 */
  private int kyotaku(int kyotaku, int deposited) {
    int max = ScenarioLimits.maxKyotaku(variant);
    require(
        kyotaku >= deposited && kyotaku <= max,
        "edits.kyotaku",
        "kyotaku must be between "
            + deposited
            + " (riichi sticks deposited in this round) and "
            + max
            + ".");
    return kyotaku;
  }

  private List<Integer> scores(List<Integer> scores) {
    requireEachSeat("edits.scores", "scores", scores);
    List<Integer> opening = new ArrayList<>();
    for (int seat = 0; seat < variant.seats(); seat++) {
      int score = scores.get(seat);
      String name = "edits.scores[" + seat + "]";
      require(
          score % ScenarioLimits.POINT_UNIT == 0,
          name,
          "scores must be multiples of " + ScenarioLimits.POINT_UNIT + ".");
      require(
          score >= ScenarioLimits.MIN_SCORE && score <= ScenarioLimits.MAX_SCORE,
          name,
          "the score is out of range.");
      opening.add(round.opening().scores().get(seat) + score - table.players().get(seat).score());
    }
    return opening;
  }

  private List<Integer> nukiChange(List<Integer> counts) {
    if (counts.isEmpty()) return table.players().stream().map(player -> 0).toList();
    requireEachSeat("edits.nuki", "counts", counts);
    int max = variant.has(RuleFlag.NUKI) ? Tiles.COPIES : 0;
    List<Integer> change = new ArrayList<>();
    for (int seat = 0; seat < variant.seats(); seat++) {
      int count = counts.get(seat);
      require(
          count >= 0 && count <= max,
          "edits.nuki[" + seat + "]",
          "the kita count must be between 0 and " + max + ".");
      change.add(count - table.players().get(seat).nuki());
    }
    return change;
  }

  private String code(int tile) {
    return TileCode.of(variant.tiles(), tile);
  }

  private void requireEachSeat(String name, String what, List<Integer> values) {
    if (values.size() != variant.seats())
      throw new ReviewerException(
          ErrorCode.INVALID_REQUEST, name + " must contain " + variant.seats() + " " + what + ".");
  }

  private void requireFirst(String name, Object... place) {
    require(edited.add(List.of(place)), name, "the same tile is edited twice.");
  }

  private static void require(boolean valid, String name, String problem) {
    if (!valid) throw ScenarioEdits.invalid(name + ": " + problem);
  }
}
