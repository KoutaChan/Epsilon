package com.epsilon.reviewer.scenario;

import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.record.RecordEvent;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.scenario.ScenarioWarning.Furiten;
import java.util.ArrayList;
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
  private final EditPlan plan;
  private final RuleWorkspace ws;

  private NukiSearch(EditPlan plan, RuleWorkspace ws) {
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
   * 取り消す北抜きを 1 通りに決めて、ほかの変更も当てた局。
   *
   * @param before 北抜きを取り消しただけの局の振聴
   * @param after 牌も変えた局の振聴
   * @param rounds 北抜きを増やす巡目だけが違う局
   */
  private record Removal(Furiten before, Furiten after, Map<Mark, SeatRound> rounds) {}

  /**
   * @param recorded 記録のままの、判断までの局
   * @throws ReviewerException invalid_edit（変更した後の局では、記録の手が合法でないか、北抜きを増減できない）
   */
  static SeatRound find(SeatRound recorded, EditPlan plan, RuleWorkspace ws) {
    var search = new NukiSearch(plan, ws);
    List<Removal> removals = search.removals(recorded);
    Situation target = search.target(recorded, removals);
    return removals.stream()
        .flatMap(removal -> removal.rounds.entrySet().stream())
        .min(
            Comparator.comparing(
                round -> target.changesTo(round.getKey().situation), ScenarioWarning.LIGHTEST))
        .orElseThrow()
        .getValue();
  }

  /**
   * 記録のままの局の状況。振聴だけは牌の変更でも変わるので、変わるなら変えた後の物にする。その振聴が取り消す北抜きによって違うなら、
   * 残した北抜きのせいで振聴になっただけなので、振聴でない方にする。
   */
  private Situation target(SeatRound recorded, List<Removal> removals) {
    Situation situation = situation(recorded);
    if (removals.stream().allMatch(removal -> removal.before == removal.after)) return situation;
    boolean furiten = removals.stream().allMatch(removal -> removal.after != null);
    return situation.withFuriten(furiten ? removals.getFirst().after : null);
  }

  private List<Removal> removals(SeatRound recorded) {
    List<SeatRound> removed = List.of(recorded);
    for (int seat = 0; seat < plan.nukiChange().size(); seat++)
      for (int change = plan.nukiChange().get(seat); change < 0; change++)
        removed = removeOne(removed, seat);
    List<Removal> removals = new ArrayList<>();
    ReviewerException refused = null;
    for (SeatRound round : removed) {
      try {
        removals.add(edit(round));
      } catch (ReviewerException impossible) {
        refused = impossible;
      }
    }
    if (removals.isEmpty()) throw refused;
    return removals;
  }

  private static List<SeatRound> removeOne(List<SeatRound> rounds, int seat) {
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

  /**
   * 牌を変えてから、北抜きを増やす。取り消して空いた北は牌の変更に使え、残った北は増やす分に使える。
   *
   * @param removed 北抜きを取り消した局
   */
  private Removal edit(SeatRound removed) {
    SeatRound edited = plan.apply(removed);
    Situation before;
    Situation after;
    try {
      before = situation(removed);
      after = situation(edited);
    } catch (IllegalArgumentException | IllegalStateException illegal) {
      throw ScenarioEdits.invalid(
          "edits: the recorded play before the decision is not legal after the edits ("
              + illegal.getMessage()
              + ").");
    }
    Map<Mark, SeatRound> rounds = Map.of(mark(edited, after), edited);
    for (int seat = 0; seat < plan.nukiChange().size(); seat++)
      for (int change = plan.nukiChange().get(seat); change > 0; change--)
        rounds = addOne(rounds.values(), seat);
    return new Removal(before.furiten(), after.furiten(), rounds);
  }

  private Map<Mark, SeatRound> addOne(Collection<SeatRound> rounds, int seat) {
    Map<Mark, SeatRound> added = new LinkedHashMap<>();
    for (SeatRound round : rounds) {
      int north = EditPlan.unseenNorth(round, seat);
      for (int draw : drawsBySpread(round, seat)) {
        SeatRound candidate = round.withNuki(draw, north);
        try {
          added.putIfAbsent(mark(candidate, situation(candidate)), candidate);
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
  private Situation situation(SeatRound round) {
    return Situation.of(round.replay(ws).view());
  }

  private static Mark mark(SeatRound round, Situation situation) {
    return new Mark(
        situation, round.spareWall().stream().map(spare -> Math.min(spare, Tiles.COPIES)).toList());
  }

  /** その席のツモを早い順に並べ、北抜きの補充のツモは後に回す。 */
  private static List<Integer> drawsBySpread(SeatRound round, int seat) {
    return round.draws(seat).stream()
        .sorted(
            Comparator.comparing(
                draw -> draw > 0 && round.events().get(draw - 1) instanceof RecordEvent.Nuki))
        .toList();
  }
}
