package com.epsilon.prism.input;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.EngineDecisionKind;
import com.epsilon.mahjong.rules.RuleFlag;
import com.epsilon.prism.TableWalk;
import com.epsilon.prism.input.InputBlob.ActionColumn;
import com.epsilon.prism.input.InputBlob.Axis;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputSchema.ActionRole;
import com.epsilon.prism.input.InputSchema.TransitionField;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;
import org.testng.annotations.Test;

/** 対局中の全ての判断で、手から遷移や基準の手への参照を照合する。 */
public class TokenizerWalkTest {

  @Test(dataProvider = "formats", dataProviderClass = InputFormatTest.class)
  public void legalActionsReferToTheirTransitionsAndBaseActions(InputFormat format) {
    var row = new RowEncoder(format);
    var kinds = EnumSet.noneOf(EngineDecisionKind.class);
    var actions = EnumSet.noneOf(Action.Type.class);
    for (var policy : TableWalk.Policy.values()) {
      new TableWalk(format.variant(), policy)
          .run(
              7000 + policy.ordinal(),
              3,
              (engine, slot) -> {
                Observation o = row.encode(engine, slot);
                kinds.add(o.decisionKind());
                checkActions(row, o, actions);
              });
    }
    assertTrue(kinds.contains(EngineDecisionKind.TURN));
    assertTrue(kinds.contains(EngineDecisionKind.RESPONSE));
    assertTrue(kinds.contains(EngineDecisionKind.POST_CALL_DAHAI));
    assertTrue(actions.contains(Action.Type.RIICHI_DAHAI));
    assertTrue(
        actions.contains(Action.Type.TSUMO_AGARI) || actions.contains(Action.Type.RON_AGARI));
    assertEquals(actions.contains(Action.Type.NUKI), format.variant().has(RuleFlag.NUKI));
    assertEquals(actions.contains(Action.Type.CHI), format.variant().has(RuleFlag.CHI));
  }

  @Test(dataProvider = "formats", dataProviderClass = InputFormatTest.class)
  public void twinDiscardsDifferOnlyInSelectionWhenTheirTransitionsAreSeparate(InputFormat format) {
    var scene =
        PlayedScene.first(format.variant()).hand(0, "123p456p789s11s44z").draws("2p").start();
    var row = new RowEncoder(format);
    var o = row.at(scene, 0);
    var legal = scene.legal(0);
    for (boolean riichi : List.of(false, true)) {
      int hand = legal.indexOf(riichi ? "RIICHI_DAHAI(2p)" : "DAHAI(2p)");
      int drawn = legal.indexOf(riichi ? "RIICHI_TSUMOGIRI(2p)" : "DAHAI_TSUMOGIRI(2p)");
      assertTrue(hand >= 0 && drawn >= 0, legal.toString());
      assertEquals(row.bytes(Tensor.ACTION_EXACT, hand), row.bytes(Tensor.ACTION_EXACT, drawn));
      int first = row.column(hand, ActionColumn.FIRST_TRANSITION);
      int second = row.column(drawn, ActionColumn.FIRST_TRANSITION);
      if (format.generation() == InputGeneration.V2) {
        assertEquals(first, second);
        continue;
      }
      assertTrue(first != second);
      for (var tensor : Tensor.values()) {
        if (tensor.axis() != Axis.TRANSITION) continue;
        byte[] expected = row.bytes(tensor, first);
        if (tensor == Tensor.TRANSITION_CATEGORY) {
          int column = format.transition().column(TransitionField.TILE_SELECTION);
          expected[column] =
              (byte) row.id(TransitionField.TILE_SELECTION, o.action(drawn).selection());
        }
        assertEquals(row.bytes(tensor, second), expected, tensor.name());
      }
    }
  }

  private static void checkActions(RowEncoder row, Observation o, Set<Action.Type> actions) {
    int next = 0;
    for (int index = 0; index < o.legalActions(); index++) {
      Action action = o.action(index);
      actions.add(action.type());
      int source = index;
      if (row.format.generation() == InputGeneration.V2) {
        for (int earlier = 0; earlier < index; earlier++) {
          if (Observation.twins(action, o.action(earlier))) {
            source = earlier;
            break;
          }
        }
      }
      int first = source == index ? next : row.column(source, ActionColumn.FIRST_TRANSITION);
      int count =
          switch (action.type()) {
            case CHI, PON -> o.callDiscardsOf(index);
            default -> source == index ? 1 : 0;
          };
      assertEquals(row.column(index, ActionColumn.REPRESENTATIVE), source);
      assertEquals(row.column(index, ActionColumn.FIRST_TRANSITION), first);
      assertEquals(row.column(index, ActionColumn.TRANSITIONS), count);
      assertEquals(
          row.column(index, ActionColumn.ROLE), row.format.roleIndex(ActionRole.of(action.type())));
      assertBase(o, action, row.column(index, ActionColumn.BASE));
      for (int t = first; t < first + count; t++) {
        assertEquals(
            row.transition(t, TransitionField.ACTION),
            row.id(TransitionField.ACTION, action.type()));
        assertEquals(
            row.transition(t, TransitionField.TILE_SELECTION),
            row.id(TransitionField.TILE_SELECTION, action.selection()));
      }
      next += count;
    }
    assertEquals(row.batch.plan().transitions(0), next);
  }

  private static void assertBase(Observation o, Action action, int base) {
    if (action.type() == Action.Type.RIICHI_DAHAI) {
      assertEquals(o.action(base).type(), Action.Type.DAHAI);
      assertEquals(o.action(base).tile(), action.tile());
      assertEquals(o.action(base).selection(), action.selection());
      return;
    }
    boolean response =
        switch (o.decisionKind()) {
          case RESPONSE, CHANKAN, NUKI_RESPONSE -> true;
          default -> false;
        };
    if (response && action.type() != Action.Type.PASS) {
      assertEquals(o.action(base).type(), Action.Type.PASS);
    } else {
      assertEquals(base, -1);
    }
  }
}
