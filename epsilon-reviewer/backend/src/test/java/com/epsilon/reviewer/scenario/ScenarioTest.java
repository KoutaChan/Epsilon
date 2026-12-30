package com.epsilon.reviewer.scenario;

import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.Scenes;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.reviewer.TestRecords;
import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.document.ReadDocument;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.json.Json;
import com.epsilon.reviewer.record.LoadedRecord;
import com.epsilon.reviewer.review.EvaluatedDecision;
import com.epsilon.reviewer.review.InputRecorder;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.util.List;
import java.util.Set;
import org.testng.Assert;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** 変更した局面が、初めからその局面だった対局と同じになることを確かめる。 */
public class ScenarioTest {
  /** 席 0 の 2 回目の手番。席 2 が立直していて、供託が 1 本ある。 */
  private static final Position TURN =
      Position.of(
          TestRecords.scene(
              TestRecords.lastRound()
                  .hand(0, "112233m456p789s1z")
                  .hand(2, "123456789m1122p")
                  .draws("5674z9p5s")
                  .indicator("3z"),
              "2:RIICHI_TSUMOGIRI(N)"),
          0,
          1);

  @DataProvider
  public Object[][] games() {
    return new Object[][] {{Variant.TENHOU_4P, 0}, {Variant.TENHOU_3P, 0}};
  }

  @Test(dataProvider = "games")
  public void withoutEditsTheAnswerIsTheAnalysis(Variant variant, long seed) {
    LoadedRecord record = TestRecords.load(variant, seed);
    var analysed = new InputRecorder(variant);
    List<ReadDocument.Step> decisions = ReadDocument.analyze(record, analysed).decisions();
    for (int index = 0; index < decisions.size(); index++) {
      var position = new Position(record, decisions.get(index));
      Assert.assertEquals(position.input("{}"), analysed.inputs.get(index));
      JsonObject expected = position.decision().json().deepCopy();
      expected.remove("seat");
      expected.addProperty("temperature", analysed.temperature());
      expected.add("warnings", new JsonArray());
      Assert.assertEquals(position.json("{}", null), expected);
    }
  }

  /** 牌譜でした鳴きを指定すると、牌譜でその後にした打牌の判断と同じ局面になる。 */
  @Test(dataProvider = "games")
  public void aCallLeadsToTheDiscardAfterIt(Variant variant, long seed) {
    LoadedRecord record = TestRecords.load(variant, seed);
    var analysed = new InputRecorder(variant);
    ReadDocument document = ReadDocument.analyze(record, analysed);
    List<ReadDocument.Step> decisions = document.decisions();
    int calls = 0;
    for (ReadDocument.Step called : document.steps()) {
      if (called.decision() || !Set.of("chi", "pon").contains(called.event())) continue;
      int seat = called.json().get("actor").getAsInt();
      int discard = 0;
      while (decisions.get(discard).position() <= called.position()) discard++;
      int response = discard - 1;
      while (decisions.get(response).seat() != seat) response--;
      ReadDocument.Step decision = decisions.get(response);
      var model = new InputRecorder(variant);
      ScenarioAnswer answer =
          new Position(record, decision)
              .answer("{}", decision.actions().get(decision.chosen()).code(), model);
      Assert.assertEquals(model.inputs.getLast(), analysed.inputs.get(discard));
      Assert.assertEquals(TestReviewer.json(Json.write(answer)).get("table"), called.table());
      Assert.assertEquals(answer.decision().chosen(), -1);
      calls++;
    }
    Assert.assertTrue(calls > 0);
  }

  /** 河・ツモ切りの印・ドラ・手牌・ツモ牌・点・本場・供託を、一度に全て変える。 */
  @Test
  public void anEditedPositionIsTheRealOne() {
    Position real =
        Position.of(
            TestRecords.scene(
                Scenes.at(Variant.TENHOU_4P, 7, 2, 2, 37_000, 22_000, 18_900, 20_100)
                    .hand(0, "1122337m456p789s")
                    .hand(2, "123456789m1122p")
                    .hand(3, "9m147p258s123567z")
                    .draws("5274z9p0s")
                    .indicator("8p"),
                "3:DAHAI(9m)",
                "2:RIICHI_TSUMOGIRI(N)"),
            0,
            1);
    Assert.assertEquals(
        TURN.input(
            """
            {'rivers': [{'seat':3,'index':0,'tile':'9m','tsumogiri':false},
                        {'seat':0,'index':0,'tile':'S','tsumogiri':true}],
             'dora': [{'index':0,'tile':'8p'}],
             'hand': [{'index':12,'tile':'7m'},{'index':13,'tile':'5sr'}],
             'scores': [37000,22000,17900,20100], 'honba': 2, 'kyotaku': 3}
            """),
        real.input("{}"));
  }

  @DataProvider
  public Object[][] invalidEdits() {
    LoadedRecord record =
        TestRecords.scene(
            TestRecords.lastRound()
                .hand(0, "23m5678p1123789s")
                .hand(2, "123456789m1122p")
                .draws("4m57z1p"),
            "0:CHI(2m3m4m 4m)",
            "2:RIICHI_TSUMOGIRI(C)");
    Position afterCall = Position.of(record, 0, 1);
    Position afterRiichi = Position.of(record, 2, 1);
    return new Object[][] {
      {TURN, river(4, 0, "E", true), "edits.rivers[0]: seat must be between 0 and 3."},
      {TURN, river(1, 1, "E", true), "edits.rivers[0]: the river has no tile at this index"},
      {TURN, river(1, 0, "5z", true), "edits.rivers[0]: invalid tile code 5z."},
      {TURN, river(0, 0, "F", false), "edits.rivers[0]: a discard of the deciding seat keeps"},
      {afterCall, river(3, 0, "E", true), "edits.rivers[0]: a called tile cannot be edited."},
      {
        TURN,
        "'dora':[{'index':0,'tile':'E'},{'index':0,'tile':'S'}]",
        "edits.dora[1]: the same tile is edited twice."
      },
      {TURN, "'dora':[{'index':1,'tile':'E'}]", "edits.dora[0]: no dora indicator is revealed"},
      {TURN, "'hand':[{'index':14,'tile':'E'}]", "edits.hand[0]: the hand has no tile"},
      {
        afterRiichi,
        "'hand':[{'index':0,'tile':'E'}]",
        "edits.hand[0]: the hand cannot be edited after a riichi declaration."
      },
      {
        TURN,
        "'hand':[{'index':0,'tile':'5sr'}],'dora':[{'index':0,'tile':'5sr'}]",
        "edits.hand[0]: more copies of 5sr would be visible than the 1 in the set."
      },
      {TURN, "'scores':[40050,20000,19000,20000]", "edits.scores[0]: scores must be multiples of"},
      {TURN, "'scores':[40000,20000,19000,3276800]", "edits.scores[3]: the score is out of range."},
      {TURN, "'honba':256", "edits.honba: honba must be between 0 and 255."},
      {TURN, "'kyotaku':0", "edits.kyotaku: kyotaku must be between 1 "},
      {TURN, "'kyotaku':101", " and 100."},
      {TURN, "'nuki':[1,0,0,0]", "edits.nuki[0]: the kita count must be between 0 and 0."}
    };
  }

  @Test(dataProvider = "invalidEdits")
  public void anInvalidEditIsNamed(Position position, String edits, String problem) {
    ReviewerException refused =
        TestReviewer.refused(ErrorCode.INVALID_EDIT, () -> position.input("{" + edits + "}"));
    Assert.assertTrue(refused.getMessage().contains(problem), refused.getMessage());
  }

  @Test
  public void aListOfScoresNamesEverySeat() {
    Assert.assertEquals(
        TestReviewer.refused(ErrorCode.INVALID_REQUEST, () -> TURN.input("{'scores':[25000]}"))
            .getMessage(),
        "edits.scores must contain 4 scores.");
  }

  /** 鳴ける牌が無くなった応答は、モデルに聞かずに見送る。 */
  @Test
  public void aResponseWithoutCallsIsAPass() {
    for (String pick : List.of("0:PASS", "0:CHI(2m3m4m 4m)")) {
      Position response =
          Position.of(
              TestRecords.scene(
                  TestRecords.lastRound().hand(0, "23m5678p1123789s").draws("4m"), pick),
              0,
              0);
      var model = new InputRecorder(Variant.TENHOU_4P);
      EvaluatedDecision passed =
          response.answer("{" + river(3, 0, "E", true) + "}", null, model).decision();
      Assert.assertEquals(
          passed.candidates().stream()
              .map(candidate -> Action.of(candidate.actionId()).type())
              .toList(),
          List.of(Action.Type.PASS));
      Assert.assertEquals(passed.chosen(), pick.equals("0:PASS") ? 0 : -1);
      Assert.assertEquals(model.inputs, List.of());
      Assert.assertEquals(
          TestReviewer.refused(
                  ErrorCode.INVALID_EDIT,
                  () -> response.json("{}", Action.code(Action.Type.RON_AGARI)))
              .getMessage(),
          "call: the call is not a legal response at the decision.");
      Assert.assertEquals(
          TestReviewer.refused(
                  ErrorCode.INVALID_EDIT, () -> response.json("{}", Action.code(Action.Type.PASS)))
              .getMessage(),
          "call: only a chi or a pon is followed by a discard.");
    }
  }

  @Test
  public void aDecisionIsFoundOnlyAtItsPlace() {
    ScenarioQuery query = TURN.query("{}", null);
    for (int[] place : new int[][] {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}) {
      var other =
          new ScenarioQuery(
              query.round() + place[0],
              query.eventIndex() + place[1],
              query.seat() + place[2],
              query.edits(),
              null);
      TestReviewer.refused(
          ErrorCode.DECISION_NOT_FOUND, () -> LocatedDecision.find(TURN.record(), other));
    }
    var nobody = new ScenarioQuery(0, query.eventIndex(), 4, query.edits(), null);
    TestReviewer.refused(
        ErrorCode.INVALID_REQUEST, () -> LocatedDecision.find(TURN.record(), nobody));
  }

  private static String river(int seat, int index, String tile, boolean tsumogiri) {
    return "'rivers':[{'seat':%d,'index':%d,'tile':'%s','tsumogiri':%b}]"
        .formatted(seat, index, tile, tsumogiri);
  }
}
