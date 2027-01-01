package com.epsilon.prism.core;

import static com.epsilon.mahjong.rules.Variant.TENHOU_3P;
import static com.epsilon.mahjong.rules.Variant.TENHOU_4P;
import static com.epsilon.prism.core.AgariOrder.Verdict.BEST;
import static com.epsilon.prism.core.AgariOrder.Verdict.OPEN;
import static com.epsilon.prism.core.AgariOrder.Verdict.WORST;
import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.engine.Boundary;
import com.epsilon.mahjong.engine.EngineDecisionKind;
import com.epsilon.mahjong.engine.Scenes;
import com.epsilon.prism.core.AgariOrder.Order;
import com.epsilon.prism.core.AgariOrder.Verdict;
import com.epsilon.prism.input.PlayedScene;
import java.util.List;
import org.testng.annotations.Test;

public class AgariOrderTest {

  private static final String STRAIGHT = "123m456m789m11z56p";

  @Test
  public void aRiichiTsumoThatAlwaysFinishesFirstIsBest() {
    checkRiichiTsumo(new int[] {40_000, 20_000, 20_000, 20_000}, BEST, 0);
  }

  @Test
  public void aRiichiTsumoThatAlwaysFinishesLastIsWorst() {
    checkRiichiTsumo(new int[] {1_000, 39_000, 30_000, 30_000}, WORST, 3);
  }

  private static void checkRiichiTsumo(int[] scores, Verdict expected, int rank) {
    // 発・二萬・北を裏ドラ表示牌にすると、それぞれ中・三萬・東が裏ドラになる。
    var indicators = List.of("6z", "2m", "4z");
    for (int ura = 0; ura < indicators.size(); ura++) {
      PlayedScene scene = southFourTsumo(scores, STRAIGHT, true, indicators.get(ura));
      checkOrder(scene, expected);
      assertEquals(scene.play("0:TSUMO_AGARI"), Boundary.GAME_END);
      assertEquals(scene.roundEnd().score(0).ura(), ura);
      assertEquals(scene.roundEnd().next().rank(0), rank);
    }
  }

  @Test
  public void finishingInTheMiddleLeavesTheChoiceOpen() {
    var scene = southFourTsumo(new int[] {25_000, 40_000, 15_000, 20_000}, STRAIGHT, false, "6z");
    checkOrder(scene, OPEN);
    assertEquals(scene.play("0:TSUMO_AGARI"), Boundary.GAME_END);
    assertEquals(scene.roundEnd().next().rank(0), 1);
  }

  @Test
  public void escapingLastPlaceWithOneHiddenDoraLeavesTheChoiceOpen() {
    int[] scores = {12_000, 41_000, 27_000, 20_000};
    String hand = "123m678m789s22z23p";
    PlayedScene last = southFourTsumo(scores, hand, true, "6z");
    checkOrder(last, OPEN);
    assertEquals(last.play("0:TSUMO_AGARI"), Boundary.GAME_END);
    assertEquals(last.roundEnd().score(0).ura(), 0);
    assertEquals(last.roundEnd().next().rank(0), 3);

    PlayedScene third = southFourTsumo(scores, hand, true, "2m");
    checkOrder(third, OPEN);
    assertEquals(third.play("0:TSUMO_AGARI"), Boundary.GAME_END);
    assertEquals(third.roundEnd().score(0).ura(), 1);
    assertEquals(third.roundEnd().next().rank(0), 2);
  }

  @Test
  public void possibleExtensionIntoWestLeavesTheChoiceOpen() {
    // 裏ドラが 1 枚乗ると親の支払いが増え、全員が返し点に届かなくなる。
    int[] scores = {21_500, 23_000, 23_000, 32_500};
    String hand = "123m678m789s22z23p";
    PlayedScene south = southFourTsumo(scores, hand, true, "6z");
    checkOrder(south, OPEN);
    assertEquals(south.play("0:TSUMO_AGARI"), Boundary.GAME_END);
    assertEquals(south.roundEnd().score(0).ura(), 0);

    PlayedScene west = southFourTsumo(scores, hand, true, "2m");
    checkOrder(west, OPEN);
    assertEquals(west.play("0:TSUMO_AGARI"), Boundary.ROUND_END);
    assertEquals(west.roundEnd().score(0).ura(), 1);
    assertEquals(west.roundEnd().next().round(), 8);
  }

  @Test
  public void aTsumoThatDoesNotEndTheGameLeavesTheChoiceOpen() {
    PlayedScene scene = eastOneRiichiTsumo();
    checkOrder(scene, OPEN);
    assertEquals(scene.play("0:TSUMO_AGARI"), Boundary.ROUND_END);
  }

  @Test
  public void robbingAnAddedKanCanBeBestButNeverWorst() {
    checkRon(southFourChankan(new int[] {1_000, 33_000, 20_000, 46_000}), OPEN, 3);
    checkRon(southFourChankan(new int[] {40_000, 20_000, 20_000, 20_000}), BEST, 0);
  }

  @Test
  public void robbingAnExtractedNorthCanBeBestButNeverWorst() {
    checkRon(sanmaNukiRon(new int[] {1_000, 60_000, 44_000}), OPEN, 2);
    checkRon(sanmaNukiRon(new int[] {60_000, 25_000, 20_000}), BEST, 0);
  }

  private static void checkRon(PlayedScene scene, Verdict expected, int rank) {
    checkOrder(scene, expected);
    assertEquals(scene.play("0:RON_AGARI"), Boundary.GAME_END);
    assertEquals(scene.roundEnd().next().rank(0), rank);
  }

  private static void checkOrder(PlayedScene scene, Verdict expected) {
    Observation o = scene.observation(0);
    Order order = new AgariOrder(o.variant()).of(o);
    assertEquals(order.verdict(), expected);
    assertEquals(o.wins(), 1);
    assertTrue(o.legalActions() > 1);
    for (int action = 0; action < o.legalActions(); action++) {
      boolean win = o.winOf(action) >= 0;
      if (win) assertEquals(order.win(), expected == OPEN ? -1 : action);
      assertEquals(order.allows(action), expected == OPEN || win == (expected == BEST));
    }
  }

  @Test
  public void aDecisionWithoutAWinIsOpen() {
    var o =
        PlayedScene.start(Scenes.first(TENHOU_4P).hand(0, "19m258p369s147s5z6z")).observation(0);
    assertEquals(new AgariOrder(TENHOU_4P).of(o), new Order(OPEN, -1));
  }

  @Test
  public void anObservationFromAnotherVariantIsRejected() {
    var o = eastOneRiichiTsumo().observation(0);
    expectThrows(IllegalArgumentException.class, () -> new AgariOrder(TENHOU_3P).of(o));
  }

  @Test
  public void clampMovesOnlyTheWinByTheMinimumAmountToBreakATieOrReverseTheOrder() {
    for (float win : new float[] {-1f, -0.25f, 0.5f, 1f}) {
      float[] best = {0.5f, win, -0.25f};
      new Order(BEST, 1).clamp(best);
      assertEquals(best, new float[] {0.5f, win > 0.5f ? win : Math.nextUp(0.5f), -0.25f});

      float[] worst = {0.5f, win, -0.25f};
      new Order(WORST, 1).clamp(worst);
      assertEquals(worst, new float[] {0.5f, win < -0.25f ? win : Math.nextDown(-0.25f), -0.25f});
    }
  }

  @Test
  public void clampLeavesOpenValuesUntouched() {
    float[] values = {0.5f, -0.0f, 0.5f};
    new Order(OPEN, -1).clamp(values);
    assertEquals(values, new float[] {0.5f, -0.0f, 0.5f});
  }

  private static PlayedScene southFourTsumo(
      int[] scores, String hand, boolean riichi, String indicator) {
    var wall =
        tsumoWall(Scenes.at(TENHOU_4P, 7, 0, 0, scores), hand)
            .ura(0, indicator)
            .draws(riichi ? "8s8p7p3z1z8p7p3z1z4p" : "8s8p7p3z1z4p");
    PlayedScene scene = PlayedScene.start(wall);
    scene.stepTo(0, EngineDecisionKind.TURN);
    scene.play(riichi ? "0:RIICHI_TSUMOGIRI(8p)" : "0:DAHAI_TSUMOGIRI(8p)");
    return scene.passUntil(s -> s.legal(0).contains("TSUMO_AGARI"));
  }

  private static PlayedScene eastOneRiichiTsumo() {
    var wall = tsumoWall(Scenes.first(TENHOU_4P), "123m456m789m22z56p").draws("8p7p3z1z8p7p3z1z4p");
    PlayedScene scene = PlayedScene.start(wall);
    scene.play("0:RIICHI_TSUMOGIRI(8p)");
    return scene.passUntil(s -> s.legal(0).contains("TSUMO_AGARI"));
  }

  private static Scenes tsumoWall(Scenes wall, String hand) {
    return wall.hand(0, hand)
        .hand(1, "19m258p369s147s5z6z")
        .hand(2, "19m369p258s147p6z7z")
        .hand(3, "19m258p369s258s3z7z")
        .indicator("9s");
  }

  private static PlayedScene southFourChankan(int[] scores) {
    var wall =
        Scenes.at(TENHOU_4P, 7, 0, 0, scores)
            .hand(0, "123m456m789m11z5p8s")
            .hand(1, "19m258p369s147s5z6z")
            .hand(2, "19m369p258s17p3s6z7z")
            .hand(3, "44p123s456s789s1z2z")
            .indicator("7z")
            .ura(0, "6z")
            .draws("9s9p4p6p8p9p4p");
    PlayedScene scene = PlayedScene.start(wall);
    scene.stepTo(1, EngineDecisionKind.TURN);
    scene.play("1:DAHAI_TSUMOGIRI(4p)");
    scene.stepTo(3, EngineDecisionKind.RESPONSE);
    scene.play("3:PON(4p)");
    scene.play("3:DAHAI(S)");
    scene.stepTo(0, EngineDecisionKind.TURN);
    scene.play("0:RIICHI_DAHAI(8s)");
    scene.stepTo(3, EngineDecisionKind.TURN);
    scene.play("3:KAKAN(4p)");
    scene.stepTo(0, EngineDecisionKind.CHANKAN);
    return scene;
  }

  private static PlayedScene sanmaNukiRon(int[] scores) {
    var wall =
        Scenes.at(TENHOU_3P, 5, 0, 0, scores)
            .hand(0, "123p456p789s11z44z")
            .hand(1, "19m369p258s147s3z7z")
            .hand(2, "19m258p369s147s5z6z")
            .indicator("1m")
            .ura(0, "6z")
            .draws("2z4z8p4z")
            .rinshan("2z");
    PlayedScene scene = PlayedScene.start(wall);
    scene.stepTo(0, EngineDecisionKind.TURN);
    scene.play("0:NUKI");
    scene.stepTo(0, EngineDecisionKind.TURN);
    scene.play("0:RIICHI_TSUMOGIRI(S)");
    scene.stepTo(2, EngineDecisionKind.TURN);
    scene.play("2:NUKI");
    scene.stepTo(0, EngineDecisionKind.NUKI_RESPONSE);
    return scene;
  }
}
