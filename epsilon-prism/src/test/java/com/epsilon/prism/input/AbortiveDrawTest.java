package com.epsilon.prism.input;

import static com.epsilon.mahjong.rules.Variant.TENHOU_3P;
import static com.epsilon.mahjong.rules.Variant.TENHOU_4P;
import static com.epsilon.prism.input.InputGeneration.V4;
import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;

import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.Boundary;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.prism.input.InputSchema.PassedAbort;
import com.epsilon.prism.input.InputSchema.TransitionField;
import java.util.List;
import org.testng.annotations.Test;

/** 打牌が通ったときの途中流局を、実際に打牌した結果と照合する。 */
public class AbortiveDrawTest {

  /** 途中流局の入力を持つ形式の 1 行。 */
  private static RowEncoder aborts(Variant variant) {
    return new RowEncoder(InputFormat.of(variant, V4));
  }

  /** その席の判断を書き、指定した種類と主牌の手の遷移に書かれた途中流局を返す（無ければ null）。 */
  private static PassedAbort passedAbort(
      RowEncoder encoder, PlayedScene scene, int seat, Action.Type type, int tile) {
    encoder.at(scene, seat);
    int token = encoder.tokenizer.token(tile) + 1;
    PassedAbort found = null;
    int matched = 0;
    for (int transition = 0; transition < encoder.batch.plan().transitions(0); transition++) {
      if (encoder.transition(transition, TransitionField.ACTION)
              == encoder.id(TransitionField.ACTION, type)
          && encoder.transition(transition, TransitionField.MAIN_TILE) == token) {
        int value = encoder.transition(transition, TransitionField.ABORTS);
        PassedAbort abort = null;
        for (PassedAbort candidate : PassedAbort.values()) {
          if (candidate.in(encoder.format.variant())
              && encoder.id(TransitionField.ABORTS, candidate) == value) {
            abort = candidate;
          }
        }
        assertTrue(matched == 0 || abort == found, "twin transitions must agree");
        found = abort;
        matched++;
      }
    }
    assertTrue(matched > 0, "no " + type + " of tile " + tile);
    return found;
  }

  /** 4 人目が同じ風を打つ手に四風連打が書かれ、エンジンはその打牌で実際に流局する。ほかの牌を打つ手には書かれない。 */
  @Test
  public void theFourthSameWindDiscardCarriesFourWinds() {
    RowEncoder encoder = aborts(TENHOU_4P);
    PlayedScene scene =
        PlayedScene.first(TENHOU_4P)
            .hand(0, "147m258p369s1235z")
            .hand(1, "258m369p147s1246z")
            .hand(2, "369m147p258s1347z")
            .hand(3, "147m258p369s1567z")
            .draws("5m5s6m6p")
            .start();
    for (int seat = 0; seat < 3; seat++) {
      assertEquals(passedAbort(encoder, scene, seat, Action.Type.DAHAI, Tiles.TON), null);
      scene.play(seat + ":DAHAI(E)");
    }
    assertEquals(
        passedAbort(encoder, scene, 3, Action.Type.DAHAI, Tiles.TON), PassedAbort.FOUR_WINDS);
    assertEquals(passedAbort(encoder, scene, 3, Action.Type.DAHAI, Tiles.HAKU), null);
    assertEquals(passedAbort(encoder, scene, 3, Action.Type.DAHAI, Tiles.M1), null);
    assertEquals(scene.play("3:DAHAI(E)"), Boundary.ROUND_END);
  }

  /** 最初の打牌に違う風か数牌が混じるか、鳴きで巡が途切れると、4 人目の同じ風の打牌に四風連打は書かれない。 */
  @Test
  public void aDifferentFirstDiscardOrACallBreaksFourWinds() {
    RowEncoder encoder = aborts(TENHOU_4P);
    for (String second : List.of("1:DAHAI(S)", "1:DAHAI(2m)")) {
      PlayedScene scene =
          PlayedScene.first(TENHOU_4P)
              .hand(0, "147m258p369s1235z")
              .hand(1, "258m369p147s1246z")
              .hand(2, "369m147p258s1347z")
              .hand(3, "147m258p369s1567z")
              .draws("5m5s6m6p")
              .start();
      scene.play("0:DAHAI(E)");
      scene.play(second);
      scene.play("2:DAHAI(E)");
      assertEquals(passedAbort(encoder, scene, 3, Action.Type.DAHAI, Tiles.TON), null, second);
      assertEquals(scene.play("3:DAHAI(E)"), Boundary.DECISIONS, second);
    }
    PlayedScene called =
        PlayedScene.first(TENHOU_4P)
            .hand(0, "147m258p369s1235z")
            .hand(1, "258m369p147s2346z")
            .hand(2, "369m147p258s1347z")
            .hand(3, "147m258p36s11567z")
            .draws("5m5s6m6p9m")
            .start();
    called.play("0:DAHAI(E)");
    called.play("3:PON(E)");
    called.play("3:DAHAI(C)");
    called.play("0:DAHAI_TSUMOGIRI(5s)");
    called.play("1:DAHAI_TSUMOGIRI(6m)");
    assertEquals(passedAbort(encoder, called, 2, Action.Type.DAHAI, Tiles.TON), null);
  }

  /** ほかの 3 人が立直しているときの立直の宣言牌に四家立直が書かれ、同じ牌のダマの打牌には書かれない。 */
  @Test
  public void theFourthRiichiDeclarationCarriesFourRiichi() {
    RowEncoder encoder = aborts(TENHOU_4P);
    PlayedScene scene =
        PlayedScene.first(TENHOU_4P)
            .hand(0, "123m456m789m1122z")
            .hand(1, "123p456p789p3344z")
            .hand(2, "123s456s789s5566z")
            .hand(3, "234m567p678s99m77z")
            .draws("1s9p1p1s")
            .start();
    scene.play("0:RIICHI_TSUMOGIRI(1s)");
    scene.play("1:RIICHI_TSUMOGIRI(9p)");
    assertEquals(passedAbort(encoder, scene, 2, Action.Type.RIICHI_DAHAI, Tiles.P1), null);
    scene.play("2:RIICHI_TSUMOGIRI(1p)");
    assertEquals(
        passedAbort(encoder, scene, 3, Action.Type.RIICHI_DAHAI, Tiles.S1),
        PassedAbort.FOUR_RIICHI);
    assertEquals(passedAbort(encoder, scene, 3, Action.Type.DAHAI, Tiles.S1), null);
    assertEquals(scene.play("3:RIICHI_TSUMOGIRI(1s)"), Boundary.ROUND_END);
  }

  /** 2 人の槓が合わせて 4 つになった後の打牌に四槓散了が書かれる。1 人で 4 つ槓した後の打牌には書かれない。 */
  @Test
  public void aDiscardAfterFourKansByTwoSeatsCarriesFourKans() {
    RowEncoder encoder = aborts(TENHOU_4P);
    PlayedScene two =
        PlayedScene.first(TENHOU_4P)
            .hand(0, "1111m2222m58p1s67z")
            .hand(1, "3333m4444m137s56z")
            .hand(2, "99p147s258s9m1234z")
            .hand(3, "147p258p369s4567z")
            .draws("9s9p")
            .rinshan("2z3z2p3p")
            .start();
    two.play("0:ANKAN(1m)");
    two.play("0:ANKAN(2m)");
    MeldInputTest.assertBoardFacts(
        two, TENHOU_4P, 0, 0, Tiles.bit(Tiles.M1) | Tiles.bit(Tiles.M2), 4);
    assertEquals(passedAbort(encoder, two, 0, Action.Type.DAHAI, Tiles.S9), null);
    two.play("0:DAHAI(9s)");
    two.play("1:ANKAN(3m)");
    two.play("1:ANKAN(4m)");
    assertEquals(passedAbort(encoder, two, 1, Action.Type.DAHAI, Tiles.P9), PassedAbort.FOUR_KANS);
    assertEquals(two.play("1:DAHAI(9p)"), Boundary.ROUND_END);

    PlayedScene one =
        PlayedScene.first(TENHOU_4P)
            .hand(0, "1111m2222m3333m4m")
            .hand(1, "147p258p369s1234z")
            .hand(2, "258p369p147s1234z")
            .hand(3, "369p147p258s5567z")
            .draws("4m")
            .rinshan("4m4m9s9p")
            .start();
    one.play("0:ANKAN(1m)");
    one.play("0:ANKAN(2m)");
    one.play("0:ANKAN(3m)");
    one.play("0:ANKAN(4m)");
    assertEquals(passedAbort(encoder, one, 0, Action.Type.DAHAI, Tiles.S9), null);
    assertEquals(one.play("0:DAHAI(9s)"), Boundary.DECISIONS);
  }

  /** 三人打ちの語彙は四槓散了だけで、四風連打と四家立直は持たない。3 人が同じ風を打っても何も書かれない。 */
  @Test
  public void threePlayerInputsCarryOnlyFourKans() {
    RowEncoder encoder = aborts(TENHOU_3P);
    assertEquals(
        encoder.format.transition().spec(TransitionField.ABORTS).values().constants(),
        List.of(PassedAbort.FOUR_KANS));
    assertEquals(
        aborts(TENHOU_4P).format.transition().spec(TransitionField.ABORTS).values().constants(),
        List.of(PassedAbort.values()));
    PlayedScene scene =
        PlayedScene.first(TENHOU_3P)
            .hand(0, "19m258p369s147s1z6z")
            .hand(1, "19m369p258s147p1z7z")
            .hand(2, "19m147p258s369s1z5z")
            .draws("2z3z4z")
            .start();
    scene.play("0:DAHAI(E)");
    scene.play("1:DAHAI(E)");
    assertEquals(passedAbort(encoder, scene, 2, Action.Type.DAHAI, Tiles.TON), null);
    assertEquals(scene.play("2:DAHAI(E)"), Boundary.DECISIONS);
  }
}
