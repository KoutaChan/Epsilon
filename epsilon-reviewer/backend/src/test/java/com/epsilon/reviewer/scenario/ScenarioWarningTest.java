package com.epsilon.reviewer.scenario;

import com.epsilon.reviewer.TestRecords;
import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.record.LoadedRecord;
import org.testng.Assert;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** 変更のために、振聴や一発などの状況が変わったことを伝える。 */
public class ScenarioWarningTest {
  /** 席 0 が東単騎で聴牌している。席 1 が 9s を打った後、席 3 の 4p をチーできる。 */
  private static final LoadedRecord TENPAI =
      TestRecords.scene(TestRecords.lastRound().hand(0, "123456789m123p1z").draws("56z9s7z4p"));

  /** 席 0 が 1 巡目に東単騎で立直した後、席 3 が東を打つ。 */
  private static final LoadedRecord RIICHI =
      TestRecords.scene(
          TestRecords.lastRound().hand(0, "123456789m123p1z").draws("56z9s71z"),
          "0:RIICHI_TSUMOGIRI(F)");

  /** 三人打ちで、席 2 が 1 巡目の打牌をした後に、席 0 がダブル立直をする。 */
  private static final LoadedRecord DOUBLE_RIICHI =
      TestRecords.scene(
          TestRecords.lastThreePlayerRound()
              .hand(0, "111222333p4567s")
              .hand(1, "19m1479p258s1235z")
              .hand(2, "19m258p147s12356z")
              .draws("567z"),
          "0:RIICHI_TSUMOGIRI(F)");

  /** 三人打ちで、席 0 が 1 巡目に北を抜く。 */
  private static final LoadedRecord KITA =
      TestRecords.scene(
          TestRecords.lastThreePlayerRound().hand(0, "19m123456p78999s").draws("54z"), "0:NUKI");

  /** 三人打ちで、席 2 が加槓した後に北を抜き、槓ドラをめくってから、暗槓する。 */
  private static final LoadedRecord KITA_AFTER_KAN =
      TestRecords.scene(
          TestRecords.lastThreePlayerRound()
              .hand(0, "19m147p169s12356z")
              .hand(2, "1m2258p3337s1235z")
              .draws("5z2p67z2p")
              .rinshan("4z38s"),
          "2:PON(2p)",
          "2:KAKAN(2p)",
          "2:NUKI",
          "2:ANKAN(3s)");

  @DataProvider
  public Object[][] changes() {
    return new Object[][] {
      {
        Position.of(TENPAI, 0, 1),
        "{'rivers':[{'seat':0,'index':0,'tile':'E','tsumogiri':true}]}",
        "[{'kind':'furiten','gained':true,'furiten':'discard'}]"
      },
      {
        Position.of(TENPAI, 0, 1),
        "{'hand':[{'index':12,'tile':'9s'}]}",
        "[{'kind':'furiten','gained':true,'furiten':'temporary'}]"
      },
      {
        Position.of(RIICHI, 0, 1),
        "{'rivers':[{'seat':1,'index':0,'tile':'E','tsumogiri':true}]}",
        "[{'kind':'furiten','gained':true,'furiten':'riichi'}]"
      },
      {
        Position.of(DOUBLE_RIICHI, 1, 0),
        "{'nuki':[0,0,1]}",
        "[{'kind':'double_riichi','seat':0,'gained':false},{'kind':'first_turn','gained':false}]"
      },
      {
        Position.of(DOUBLE_RIICHI, 2, 1),
        "{'nuki':[0,1,0]}",
        "[{'kind':'ippatsu','seat':0,'gained':false}]"
      },
      {
        Position.of(KITA, 0, 1),
        "{'nuki':[0,0,0]}",
        "[{'kind':'first_turn','gained':true},{'kind':'rinshan','gained':false}]"
      },
      {Position.last(KITA), "{'nuki':[0,0,0]}", "[{'kind':'last_tile','gained':false}]"},
      {
        Position.of(KITA_AFTER_KAN, 0, 2),
        "{'nuki':[0,0,0]}",
        "[{'kind':'kan_dora_delay','gained':true}]"
      }
    };
  }

  /** @param warnings 期待する答えの warnings。文字列は ' で囲む */
  @Test(dataProvider = "changes")
  public void aChangedSituationIsReported(Position position, String edits, String warnings) {
    Assert.assertEquals(
        position.json(edits, null).get("warnings"),
        TestReviewer.json("{'warnings':" + warnings + "}").get("warnings"));
  }
}
