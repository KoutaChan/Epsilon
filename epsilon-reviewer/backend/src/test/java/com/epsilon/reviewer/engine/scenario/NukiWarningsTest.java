package com.epsilon.reviewer.engine.scenario;

import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.engine.SeatTable;
import com.epsilon.mahjong.engine.SeatView;
import com.epsilon.mahjong.engine.WinSettlementProjection;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.score.ScoringYaku;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.reviewer.engine.scenario.ScenarioWarning.Code;
import java.util.List;
import org.testng.Assert;
import org.testng.annotations.Test;

public class NukiWarningsTest {
  @Test
  public void lastReplacementDrawIsRinshanNotHaitei() {
    SeatView ordinary = lastDraw(false, false);
    SeatView haitei = lastDraw(true, false);
    SeatView replacement = lastDraw(false, true);
    Assert.assertEquals(replacement.liveLeft(), 0);
    Assert.assertTrue(replacement.last().rinshan());
    Assert.assertEquals(
        NukiRewriter.warnings(ordinary, replacement, false),
        List.of(ScenarioWarning.table(Code.RINSHAN_GAINED)));
    Assert.assertEquals(
        NukiRewriter.warnings(haitei, replacement, false),
        List.of(ScenarioWarning.table(Code.RINSHAN_GAINED), ScenarioWarning.table(Code.HAITEI_LOST)));
  }

  private static SeatView lastDraw(boolean earlierKita, boolean finalKita) {
    return lastTurn(earlierKita, finalKita, false);
  }

  @Test
  public void lastDiscardAfterKitaGainsHoutei() {
    SeatView original = lastTurn(false, false, true);
    SeatView edited = lastTurn(false, true, true);
    Assert.assertEquals(original.liveLeft(), 1);
    Assert.assertEquals(edited.liveLeft(), 0);
    Assert.assertEquals(NukiRewriter.warnings(edited, original, false),
        List.of(ScenarioWarning.table(Code.HAITEI_LOST)));
    var projection = new WinSettlementProjection(edited.variant());
    int ron = Action.code(Action.Type.RON_AGARI);
    var ws = new RuleWorkspace(edited.variant());
    projection.load(original, ron, ws);
    Assert.assertFalse(projection.score().has(ScoringYaku.HOUTEI));
    projection.load(edited, ron, ws);
    Assert.assertTrue(projection.score().has(ScoringYaku.HOUTEI));
    Assert.assertFalse(projection.score().has(ScoringYaku.HAITEI));
    Assert.assertEquals(NukiRewriter.warnings(original, edited, false),
        List.of(ScenarioWarning.table(Code.HAITEI_GAINED)));
  }

  private static SeatView lastTurn(boolean earlierKita, boolean finalKita, boolean discard) {
    var variant = Variant.TENHOU_3P;
    var table = new SeatTable(variant, discard ? 0 : 2);
    var ws = new RuleWorkspace(variant);
    table.startScenario(0, 0, 0, new int[] {35000, 35000, 35000},
        new int[] {0, 1, 36, 37, 44, 45, 52, 53, 72, 73, 80, 81, discard ? 96 : 120}, 32);
    int[] draws = java.util.stream.IntStream.range(36, 120)
        .filter(tile -> tile / 4 != 9 && tile / 4 != 11 && tile / 4 != 13
            && tile / 4 != 18 && tile / 4 != 20 && tile / 4 != 24)
        .toArray();
    for (int turn = 0; turn < 54; turn++) {
      int seat = turn % 3;
      if (turn == 0 && earlierKita || turn == 53 && finalKita) {
        int north = Tiles.physicalId(Tiles.PEI, 1);
        table.draw(seat, north, ws);
        table.nuki(seat, north, ws);
      }
      int tile = discard && turn == 53 ? 97 : draws[turn];
      table.draw(seat, tile, ws);
      if (turn < 53 || discard) table.discard(seat, tile, true, false, ws);
    }
    return table.view();
  }
}
