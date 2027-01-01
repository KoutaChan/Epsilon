package com.epsilon.prism.input;

import static com.epsilon.mahjong.rules.Variant.TENHOU_3P;
import static com.epsilon.prism.input.RowEncoder.action;
import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.engine.EngineDecisionKind;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.engine.Scenes;
import com.epsilon.mahjong.rules.RankUtility;
import com.epsilon.mahjong.rules.RoundOutcome;
import com.epsilon.mahjong.rules.Settlement;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.prism.TableWalk;
import com.epsilon.prism.input.InputBlob.ActionColumn;
import com.epsilon.prism.input.InputSchema.DiscardExact;
import com.epsilon.prism.input.InputSchema.SeatField;
import com.epsilon.prism.input.InputSchema.WinExact;
import java.util.Arrays;
import java.util.EnumSet;
import java.util.List;
import org.testng.annotations.Factory;
import org.testng.annotations.Test;

public class ScoreInputTest {
  private static final List<WinExact> RANKS =
      List.of(WinExact.RANK_1, WinExact.RANK_2, WinExact.RANK_3, WinExact.RANK_4);

  private final Variant variant;
  private final RowEncoder row;
  private final RankUtility utility;

  @Factory(dataProvider = "formats", dataProviderClass = InputFormatTest.class)
  public ScoreInputTest(InputFormat format) {
    variant = format.variant();
    row = new RowEncoder(format);
    utility =
        format.generation() == InputGeneration.V2 ? RankUtility.TENHOU : RankUtility.AVERAGE_RANK;
  }

  /** 首位でオーラスを迎えた子の聴牌と、その待ちで直後にロンした手を比べる。 */
  @Test
  public void aWinningWaitAndTheResultingRonUseTheSameRankUtility() {
    int[] points =
        variant == TENHOU_3P
            ? new int[] {55_000, 25_000, 25_000}
            : new int[] {40_000, 20_000, 20_000, 20_000};
    var wall =
        Scenes.at(variant, variant.lastRound(), 0, 0, points)
            .hand(0, "123p456p789p11z56s")
            .indicator("1m")
            .draws("9s8s4s");
    var scene = PlayedScene.start(wall);
    scene.stepTo(0, EngineDecisionKind.TURN);
    Observation turn = row.at(scene, 0);
    int discard = action(turn, Action.Type.DAHAI, Tiles.S8);
    int transition = row.column(discard, ActionColumn.FIRST_TRANSITION);
    float first = (float) utility.value(variant, 0);
    assertEquals(row.discardExact(transition, DiscardExact.RON_ENDS), 1f);
    assertEquals(row.discardExact(transition, DiscardExact.TSUMO_ENDS), 1f);
    assertEquals(row.discardExact(transition, DiscardExact.RON_UTILITY), first);
    assertEquals(row.discardExact(transition, DiscardExact.TSUMO_UTILITY), first);

    scene.play("0:DAHAI_TSUMOGIRI(8s)");
    scene.stepTo(1, EngineDecisionKind.TURN);
    scene.play("1:DAHAI_TSUMOGIRI(4s)");
    scene.stepTo(0, EngineDecisionKind.RESPONSE);
    int ron = action(row.at(scene, 0), Action.Type.RON_AGARI);
    assertEquals(row.winExact(ron, WinExact.ENDS), 1f);
    assertEquals(row.winExact(ron, WinExact.RANK_1), 1f);
    assertEquals(row.winExact(ron, WinExact.UTILITY), first);
  }

  @Test
  public void immediateWinColumnsMatchSettlementWithoutHiddenDora() {
    var checked = EnumSet.noneOf(Action.Type.class);
    var workspace = new RuleWorkspace(variant);
    new TableWalk(variant, TableWalk.Policy.GREEDY)
        .run(
            variant == TENHOU_3P ? 510 : 500,
            5,
            (engine, slot) -> {
              var o = row.capture(engine, slot);
              if (o.wins() == 0) return;
              row.encode(o);
              for (int i = 0; i < o.legalActions(); i++) {
                if (o.winOf(i) >= 0 && checkWin(engine, slot, o, i, workspace)) {
                  checked.add(o.action(i).type());
                }
              }
            });
    assertEquals(checked, EnumSet.of(Action.Type.TSUMO_AGARI, Action.Type.RON_AGARI));
  }

  /** 裏ドラが乗った和了は、観測にある裏ドラなしの精算と比べられない。 */
  private boolean checkWin(Engine engine, int slot, Observation o, int action, RuleWorkspace ws) {
    var boundary = engine.decisions();
    int[] choices = new int[boundary.size()];
    for (int other = 0; other < boundary.size(); other++) {
      choices[other] = other == slot ? action : PlayedScene.passOrTsumogiri(boundary, other);
    }
    Engine copy = engine.copy();
    copy.commit(choices, ws);
    var end = copy.roundEnd();
    assertEquals(end.outcome().winnerCount(), 1);
    assertEquals(end.outcome().winner(0), o.observer());
    if (end.score(0).ura() > 0) return false;

    var next = end.next();
    int rank = next.rank(o.observer());
    int points = next.score(o.observer()) - o.score(0);
    assertEquals(row.winExact(action, WinExact.POINTS), points / 10_000f);
    assertEquals(row.winExact(action, WinExact.ENDS), next.gameOver() ? 1f : 0f);
    assertEquals(
        row.winExact(action, WinExact.RENCHAN), !next.gameOver() && o.dealer() == 0 ? 1f : 0f);
    assertEquals(
        row.winExact(action, WinExact.UTILITY),
        next.gameOver() ? (float) utility.value(variant, rank) : 0f);
    for (int place = 0; place < variant.seats(); place++) {
      assertEquals(row.winExact(action, RANKS.get(place)), rank == place ? 1f : 0f);
    }
    return true;
  }

  @Test
  public void seatColumnsGiveTheMinimumScoreToOvertakeAnotherPlayer() {
    var reached = EnumSet.noneOf(PassGrade.class);
    new TableWalk(variant, TableWalk.Policy.GREEDY)
        .run(
            7251,
            2,
            (engine, slot) -> {
              Observation o = row.encode(engine, slot);
              for (int seat = 1; seat < variant.seats(); seat++) {
                checkGrade(seat, SeatField.PASS_BY_DIRECT_RON, grade(o, 0, seat, seat), reached);
                checkGrade(
                    seat,
                    SeatField.PASS_BY_OTHER_RON,
                    grade(o, 0, seat, seat == 1 ? 2 : 1),
                    reached);
                checkGrade(seat, SeatField.PASS_BY_TSUMO, grade(o, 0, seat, 0), reached);
                checkGrade(seat, SeatField.PASSED_BY_RON, grade(o, seat, 0, 0), reached);
                checkGrade(seat, SeatField.PASSED_BY_TSUMO, grade(o, seat, 0, seat), reached);
              }
            });
    assertTrue(reached.stream().anyMatch(PassGrade::scored));
  }

  private void checkGrade(int seat, SeatField field, PassGrade expected, EnumSet<PassGrade> seen) {
    assertEquals(row.seat(seat, field), row.id(field, expected), field.name());
    seen.add(expected);
  }

  /**
   * {@code winner} が {@code from} から（同じ席ならツモで）和了したとき、{@code loser} の上に出るのに要る最小の格を返す。
   * もともと上なら NOT_NEEDED、どの格でも届かなければ UNREACHABLE。
   */
  private PassGrade grade(Observation read, int winner, int loser, int from) {
    int[] deltas = new int[variant.seats()];
    int winnerSeat = read.absoluteSeat(winner);
    int loserSeat = read.absoluteSeat(loser);
    if (above(read.score(winner), winnerSeat, read.score(loser), loserSeat)) {
      return PassGrade.NOT_NEEDED;
    }
    for (PassGrade grade : PassGrade.values()) {
      if (!grade.scored()) {
        continue;
      }
      settle(grade.basePoints(), winner, from, read.dealer(), read.honba(), read.kyotaku(), deltas);
      if (above(
          read.score(winner) + deltas[winner],
          winnerSeat,
          read.score(loser) + deltas[loser],
          loserSeat)) {
        return grade;
      }
    }
    return PassGrade.UNREACHABLE;
  }

  /**
   * {@code winner} が {@code from} から（同じ席ならツモで）基本点 {@code base} で和了したときの点の移動を {@code deltas} に書く。
   * 供託は和了者が受け取る。
   */
  private void settle(
      int base, int winner, int from, int dealer, int honba, int kyotaku, int[] deltas) {
    Arrays.fill(deltas, 0);
    if (from == winner) {
      Settlement.tsumo(variant, base, winner, dealer, honba, RoundOutcome.NO_SEAT, deltas);
    } else {
      Settlement.ron(variant, base, winner, from, dealer, honba, RoundOutcome.NO_SEAT, deltas);
    }
    deltas[winner] += kyotaku * Variant.DEPOSIT;
  }

  private static boolean above(int scoreA, int seatA, int scoreB, int seatB) {
    return scoreA > scoreB || scoreA == scoreB && seatA < seatB;
  }
}
