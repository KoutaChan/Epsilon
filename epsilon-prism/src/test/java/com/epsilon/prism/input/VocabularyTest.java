package com.epsilon.prism.input;

import static com.epsilon.mahjong.rules.Variant.TENHOU_3P;
import static com.epsilon.mahjong.rules.Variant.TENHOU_4P;
import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.EngineDecisionKind;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.rules.Vocabulary;
import com.epsilon.prism.input.EventTable.PublicEvent;
import com.epsilon.prism.input.InputSchema.ActionRole;
import com.epsilon.prism.input.InputSchema.OpenSuit;
import java.util.EnumSet;
import org.testng.annotations.Test;

public class VocabularyTest {

  @Test(dataProvider = "variants", dataProviderClass = InputFormatTest.class)
  public void zeroMeansAbsentAndIdsStartAtOneInVariantOrder(Variant variant) {
    assertIds(Vocabulary.of(Action.Type.class, variant));
    assertIds(Vocabulary.of(Action.TileSelection.class, variant));
    assertIds(Vocabulary.of(EngineDecisionKind.class, variant));
    assertIds(Vocabulary.of(PublicEvent.class, variant));
    assertIds(Vocabulary.of(OpenSuit.class, variant));
  }

  private static <E extends Enum<E>> void assertIds(Vocabulary<E> values) {
    assertEquals(Ids.of(values, null), 0);
    for (int i = 0; i < values.size(); i++) {
      assertEquals(Ids.of(values, values.get(i)), i + 1);
    }
  }

  @Test
  public void onlyThreePlayerVocabulariesIncludeNorthExtraction() {
    var actions = Vocabulary.of(Action.Type.class, TENHOU_4P);
    var kinds = Vocabulary.of(EngineDecisionKind.class, TENHOU_4P);
    var events = Vocabulary.of(PublicEvent.class, TENHOU_4P);
    expectThrows(IllegalArgumentException.class, () -> Ids.of(actions, Action.Type.NUKI));
    expectThrows(
        IllegalArgumentException.class, () -> Ids.of(kinds, EngineDecisionKind.NUKI_RESPONSE));
    expectThrows(IllegalArgumentException.class, () -> Ids.of(events, PublicEvent.NUKI));
    assertTrue(Vocabulary.of(PublicEvent.class, TENHOU_3P).constants().contains(PublicEvent.NUKI));
    assertTrue(
        Vocabulary.of(EngineDecisionKind.class, TENHOU_3P)
            .constants()
            .contains(EngineDecisionKind.NUKI_RESPONSE));
  }

  @Test
  public void threePlayerVocabulariesExcludeChiAndKeepManzuSeparate() {
    var types = Vocabulary.of(Action.Type.class, TENHOU_3P);
    var events = Vocabulary.of(PublicEvent.class, TENHOU_3P);
    expectThrows(IllegalArgumentException.class, () -> Ids.of(types, Action.Type.CHI));
    expectThrows(IllegalArgumentException.class, () -> Ids.of(events, PublicEvent.CHI));
    assertEquals(
        EnumSet.copyOf(Vocabulary.of(OpenSuit.class, TENHOU_3P).constants()),
        EnumSet.of(OpenSuit.FIRST, OpenSuit.SECOND, OpenSuit.MANZU, OpenSuit.HONORS));
  }

  @Test(dataProvider = "formats", dataProviderClass = InputFormatTest.class)
  public void legalActionTypesUseExactlyTheAvailableRoles(InputFormat format) {
    var types = Vocabulary.of(Action.Type.class, format.variant());
    var used = EnumSet.noneOf(ActionRole.class);
    for (Action.Type type : types.constants()) {
      var role = ActionRole.of(type);
      assertEquals(format.roles().get(format.roleIndex(role)), role);
      used.add(role);
    }
    assertEquals(used, EnumSet.copyOf(format.roles()));
    assertEquals(used.contains(ActionRole.NUKI), format.variant() == TENHOU_3P);
    assertTrue(ActionRole.NUKI.gate());
    assertFalse(ActionRole.NUKI.endsHand());
    assertEquals(ActionRole.of(Action.Type.CHI), ActionRole.CALL);
    assertEquals(ActionRole.of(Action.Type.PON), ActionRole.CALL);
    assertEquals(ActionRole.of(Action.Type.DAIMINKAN), ActionRole.CALL);
    assertEquals(ActionRole.of(Action.Type.ANKAN), ActionRole.KAN);
    assertEquals(ActionRole.of(Action.Type.KAKAN), ActionRole.KAN);
  }
}
