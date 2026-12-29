package com.epsilon.reviewer.scenario;

import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.record.RecordEvent;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.reviewer.error.ReviewerException;
import java.util.Collection;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 変更を全て当てた局を探す。変更は北抜きの数だけを指定し、どの巡目に抜いたかは指定しない。そこで、記録の手が合法なままの抜き方のうち、判断の
 * 時点の状況が最も変わらない物を選ぶ。状況が同じなら、取り消すのは遅い北抜き、増やすのは早い巡目とし、続けて抜く形はなるべく避ける。
 */
final class NukiSearch {
  private final SeatRound recorded;
  private final EditPlan plan;
  private final RuleWorkspace ws;

  private NukiSearch(SeatRound recorded, EditPlan plan, RuleWorkspace ws) {
    this.recorded = recorded;
    this.plan = plan;
    this.ws = ws;
  }

  /**
   * 局を区別する目印。状況と、後から北抜きを増やせる余地が同じ局は、どれか 1 つだけを残せばよい。
   *
   * @param spareWall {@link SeatRound#spareWall} を、増やせる北の最大の数で頭打ちにした物
   */
  private record Mark(Situation situation, List<Integer> spareWall) {}

  /**
   * @param recorded 記録のままの、判断までの局
   * @throws ReviewerException invalid_edit（変更した後の局では、記録の手が合法でないか、北抜きを増減できない）
   */
  static SeatRound find(SeatRound recorded, EditPlan plan, RuleWorkspace ws) {
    return new NukiSearch(recorded, plan, ws).find();
  }

  /** 取り消して空いた北を牌の変更に使い、残った北を増やす分に使えるように、取り消す・牌を変える・増やすの順に当てる。 */
  private SeatRound find() {
    int seats = recorded.variant().seats();
    List<SeatRound> removed = List.of(recorded);
    for (int seat = 0; seat < seats; seat++)
      for (int change = plan.nukiChange().get(seat); change < 0; change++)
        removed = removeOne(removed, seat);
    Map<Mark, SeatRound> rounds = edit(removed);
    for (int seat = 0; seat < seats; seat++)
      for (int change = plan.nukiChange().get(seat); change > 0; change--)
        rounds = addOne(rounds.values(), seat);
    Situation target = target();
    return rounds.entrySet().stream()
        .min(
            Comparator.comparing(
                round -> target.changesTo(round.getKey().situation), ScenarioWarning.LIGHTEST))
        .orElseThrow()
        .getValue();
  }

  private List<SeatRound> removeOne(List<SeatRound> rounds, int seat) {
    List<SeatRound> removed =
        rounds.stream()
            .flatMap(
                round ->
                    round.nukis(seat).reversed().stream()
                        .flatMap(nuki -> round.withoutNuki(nuki).stream()))
            .distinct()
            .toList();
    if (removed.isEmpty())
      throw ScenarioEdits.invalid(
          "edits.nuki["
              + seat
              + "]: a kita cannot be taken back before its replacement draw, or before the dora"
              + " indicator it revealed can move to a later action.");
    return removed;
  }

  private Map<Mark, SeatRound> edit(List<SeatRound> rounds) {
    Map<Mark, SeatRound> edited = new LinkedHashMap<>();
    String problem = null;
    for (SeatRound round : rounds) {
      try {
        add(edited, plan.apply(round));
      } catch (IllegalArgumentException | IllegalStateException illegal) {
        problem = illegal.getMessage();
      }
    }
    if (edited.isEmpty())
      throw ScenarioEdits.invalid(
          "edits: the recorded play before the decision is not legal after the edits ("
              + problem
              + ").");
    return edited;
  }

  private Map<Mark, SeatRound> addOne(Collection<SeatRound> rounds, int seat) {
    Map<Mark, SeatRound> added = new LinkedHashMap<>();
    for (SeatRound round : rounds) {
      int north = EditPlan.unseenNorth(round, seat);
      for (int draw : drawsBySpread(round, seat)) {
        try {
          add(added, round.withNuki(draw, north));
        } catch (IllegalArgumentException | IllegalStateException illegal) {
          // このツモの前では抜けない。
        }
      }
    }
    if (added.isEmpty())
      throw ScenarioEdits.invalid(
          "edits.nuki["
              + seat
              + "]: this seat has no draw before the decision that leaves enough live wall for one"
              + " more kita and the recorded play after it.");
    return added;
  }

  /** @throws RuntimeException 記録の手が合法でない（{@link SeatRound#replay}） */
  private void add(Map<Mark, SeatRound> rounds, SeatRound round) {
    Situation situation = Situation.of(round.replay(ws).view());
    List<Integer> spareWall =
        round.spareWall().stream().map(spare -> Math.min(spare, Tiles.COPIES)).toList();
    rounds.putIfAbsent(new Mark(situation, spareWall), round);
  }

  /** その席のツモを早い順に並べ、北抜きの補充のツモは後に回す。 */
  private static List<Integer> drawsBySpread(SeatRound round, int seat) {
    return round.draws(seat).stream()
        .sorted(
            Comparator.comparing(
                draw -> draw > 0 && round.events().get(draw - 1) instanceof RecordEvent.Nuki))
        .toList();
  }

  /** 牌の変更だけを当てた局の状況。北が足りないなどで当てられなければ、記録のままの局の状況。 */
  private Situation target() {
    try {
      return Situation.of(plan.apply(recorded).replay(ws).view());
    } catch (ReviewerException | IllegalArgumentException | IllegalStateException unplayable) {
      return Situation.of(recorded.replay(ws).view());
    }
  }
}
