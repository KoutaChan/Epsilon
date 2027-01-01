package com.epsilon.prism.input;

import static com.epsilon.mahjong.rules.Variant.TENHOU_3P;
import static com.epsilon.mahjong.rules.Variant.TENHOU_4P;
import static com.epsilon.prism.input.InputGeneration.V2;
import static com.epsilon.prism.input.InputGeneration.V4;
import static com.epsilon.prism.input.RowEncoder.action;
import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.EngineDecisionKind;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.prism.input.InputBlob.ActionColumn;
import com.epsilon.prism.input.InputSchema.ActionRole;
import com.epsilon.prism.input.InputSchema.OpenSuit;
import com.epsilon.prism.input.InputSchema.SeatField;
import com.epsilon.prism.input.InputSchema.TileField;
import com.epsilon.prism.input.InputSchema.TransitionField;
import java.util.List;
import org.testng.annotations.Test;

/** 副露が席の列と各牌の列にどう現れるかを調べる。 */
public class MeldInputTest {

  private static final TileTokens TOKENS = TileTokens.of(TENHOU_3P);

  /** 北を持たない不聴の手。 */
  private static final String NOTEN_A = "19m258p147s369s67z";

  private static final String NOTEN_C = "19m369p258s369s57z";

  private final RowEncoder r = new RowEncoder(InputFormat.of(TENHOU_3P, V2));

  /** 各牌の数字・色・緑一色に使えるかの印と、指定した席の面子のビットを照合する。 */
  static void assertBoardFacts(
      PlayedScene scene, Variant variant, int seat, int relativeOwner, long inMeld, int bits) {
    InputFormat format = InputFormat.of(variant, V4);
    RowEncoder row = new RowEncoder(format);
    row.at(scene, seat);
    for (int physical = 0; physical < Tiles.KINDS; physical++) {
      if (!Tiles.contains(variant.tiles().kinds(), physical)) continue;
      int token = row.tokenizer.token(physical);
      int canonical = format.tileTokens().kind(token);
      var group = Tiles.Group.of(canonical);
      assertEquals(
          row.tile(token, TileField.RANK), group.suited() ? Tiles.number(canonical) + 1 : 0);
      assertEquals(row.tile(token, TileField.SUIT), group.ordinal() + 1);
      assertEquals(
          row.tile(token, TileField.HONOR), group.suited() ? 0 : canonical - Tiles.TON + 1);
      for (int relative = 0; relative < format.seats(); relative++) {
        assertEquals(
            row.tile(token, TileField.MELDS, relative),
            relative == relativeOwner && Tiles.contains(inMeld, physical) ? bits : 0);
      }
      boolean green =
          switch (physical) {
            case Tiles.S2, Tiles.S3, Tiles.S4, Tiles.S6, Tiles.S8, Tiles.HATSU -> true;
            default -> false;
          };
      assertEquals(row.tile(token, TileField.GREEN), green ? 1 : 0);
    }
  }

  @Test
  public void chiMarksEachOfTheThreeKinds() {
    PlayedScene scene =
        PlayedScene.first(TENHOU_4P)
            .hand(0, "111m456p789s1234z")
            .hand(1, "23m456m789p11s567z")
            .draws("3z")
            .start();
    scene.play("0:DAHAI(1m)");
    String chi =
        scene.legal(1).stream()
            .filter(action -> action.startsWith("CHI"))
            .findFirst()
            .orElseThrow();
    scene.play("1:" + chi);
    long meld = Tiles.range(Tiles.M1, Tiles.M3);
    assertBoardFacts(scene, TENHOU_4P, 1, 0, meld, 1);
    scene.play(
        "1:"
            + scene.legal(1).stream()
                .filter(a -> a.startsWith("DAHAI("))
                .findFirst()
                .orElseThrow());
    for (int seat : List.of(2, 3, 0)) {
      scene.passUntil(s -> s.turnOf(seat));
      assertBoardFacts(scene, TENHOU_4P, seat, Math.floorMod(1 - seat, 4), meld, 1);
    }
  }

  /** ポンは RESPONSE の判断で、手の扱いは CALL、基準の手は見送り、遷移は鳴いた後の打牌ごとに作る。三人打ちにチーは無い。副露の色は、鳴いた席のトークンに出る。 */
  @Test
  public void ponIsTheOnlyCallAndShowsTheOpenSuit() {
    PlayedScene manzu =
        PlayedScene.first(TENHOU_3P)
            .hand(0, NOTEN_A)
            .hand(1, "11m369p258s147p5z6z")
            .hand(2, NOTEN_C)
            .draws("4z")
            .start();
    manzu.play("0:DAHAI(1m)");
    assertEquals(manzu.legal(1), List.of("PON(1m)", "PASS"));
    Observation o = r.at(manzu, 1);
    assertEquals(o.decisionKind(), EngineDecisionKind.RESPONSE);
    int pon = action(o, Action.Type.PON);
    int pass = action(o, Action.Type.PASS);
    assertEquals(r.column(pon, ActionColumn.ROLE), r.format.roleIndex(ActionRole.CALL));
    assertEquals(r.column(pon, ActionColumn.BASE), pass);
    assertEquals(r.column(pon, ActionColumn.TRANSITIONS), o.callDiscardsOf(pon));
    assertEquals(r.column(pon, ActionColumn.TRANSITIONS), 11);
    int first = r.column(pon, ActionColumn.FIRST_TRANSITION);
    for (int index = 0; index < o.callDiscardsOf(pon); index++) {
      assertEquals(
          r.transition(first + index, TransitionField.MAIN_TILE), TOKENS.token(Tiles.M1) + 1);
      assertTrue(r.transition(first + index, TransitionField.CALL_DISCARD) > 0);
    }
    manzu.play("1:PON(1m)");
    assertBoardFacts(manzu, TENHOU_3P, 1, 0, Tiles.bit(Tiles.M1), 2);
    Observation posted = r.at(manzu, 1);
    assertEquals(posted.decisionKind(), EngineDecisionKind.POST_CALL_DAHAI);
    assertEquals(r.seat(0, SeatField.OPEN_SUIT), r.id(SeatField.OPEN_SUIT, OpenSuit.MANZU));
    assertEquals(r.seat(0, SeatField.MELDS), 1);
    assertEquals(r.seat(0, SeatField.MENZEN), 0);

    PlayedScene honors =
        PlayedScene.first(TENHOU_3P)
            .hand(0, NOTEN_A)
            .hand(1, "55z19m369p258s147p")
            .hand(2, NOTEN_C)
            .draws("5z")
            .start();
    honors.play("0:DAHAI_TSUMOGIRI(P)");
    honors.play("1:PON(P)");
    r.at(honors, 1);
    assertEquals(r.seat(0, SeatField.OPEN_SUIT), r.id(SeatField.OPEN_SUIT, OpenSuit.HONORS));

    // 手に多いほうの色が正準の第 1 の色。2p のポンは、筒子の多い手では第 1 の色、索子の多い手では第 2 の色になる。
    PlayedScene pinHeavy =
        PlayedScene.first(TENHOU_3P)
            .hand(0, NOTEN_A)
            .hand(1, "22p123p456p789p1z5z")
            .hand(2, NOTEN_C)
            .draws("4z")
            .start();
    pinHeavy.play("0:DAHAI(2p)");
    pinHeavy.play("1:PON(2p)");
    r.at(pinHeavy, 1);
    assertEquals(r.seat(0, SeatField.OPEN_SUIT), r.id(SeatField.OPEN_SUIT, OpenSuit.FIRST));
    PlayedScene souHeavy =
        PlayedScene.first(TENHOU_3P)
            .hand(0, NOTEN_A)
            .hand(1, "22p123s456s789s1z5z")
            .hand(2, NOTEN_C)
            .draws("4z")
            .start();
    souHeavy.play("0:DAHAI(2p)");
    souHeavy.play("1:PON(2p)");
    r.at(souHeavy, 1);
    assertEquals(r.seat(0, SeatField.OPEN_SUIT), r.id(SeatField.OPEN_SUIT, OpenSuit.SECOND));
  }
}
