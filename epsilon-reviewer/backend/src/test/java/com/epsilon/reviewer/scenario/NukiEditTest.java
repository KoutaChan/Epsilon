package com.epsilon.reviewer.scenario;

import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.reviewer.TestRecords;
import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.document.ReadDocument;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.record.LoadedRecord;
import com.epsilon.reviewer.view.PlayerState;
import com.epsilon.reviewer.view.TableView;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;
import org.testng.Assert;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** 北抜きの数の変更。抜く巡目は指定できないので、状況がなるべく変わらない巡目を選ぶ。 */
public class NukiEditTest {
  /** 席 0 の 2 回目の手番。席 1 が 1 回目の手番で北を抜いている。 */
  private static final Position TURN =
      Position.of(
          TestRecords.scene(
              TestRecords.lastThreePlayerRound()
                  .hand(0, "19m123456p78999s")
                  .draws("564z1p2s")
                  .rinshan("7z")
                  .indicator("3z"),
              "1:NUKI"),
          0,
          1);

  @DataProvider
  public Object[][] placements() {
    return new Object[][] {
      {
        TURN,
        "{'nuki':[1,0,1]}",
        Position.of(
            TestRecords.scene(
                TestRecords.lastThreePlayerRound()
                    .hand(0, "19m123456p78999s")
                    .draws("447z1p2s")
                    .rinshan("56z")
                    .indicator("3z"),
                "2:NUKI",
                "0:NUKI"),
            0,
            2)
      },
      {
        Position.of(
            TestRecords.scene(
                TestRecords.lastThreePlayerRound()
                    .hand(0, "19m123456p789s44z")
                    .draws("564z1p2s4z37p")
                    .rinshan("7z1s")
                    .indicator("3z"),
                "1:NUKI",
                "1:NUKI"),
            0,
            2),
        "{'hand':[{'index':0,'tile':'N'}],'nuki':[0,1,0]}",
        Position.of(
            TestRecords.scene(
                TestRecords.lastThreePlayerRound()
                    .hand(0, "9m123456p789s444z")
                    .draws("564z1p2s1s37p")
                    .rinshan("7z")
                    .indicator("3z"),
                "1:NUKI"),
            0,
            2)
      },
      {
        Position.of(
            TestRecords.scene(
                TestRecords.lastThreePlayerRound()
                    .hand(0, "11m23499p789s555z")
                    .hand(1, "19m147p258s12356z")
                    .draws("6747z2s4z")
                    .rinshan("6z1m")
                    .indicator("3z"),
                "1:NUKI",
                "1:NUKI"),
            0,
            2),
        "{'hand':[{'index':5,'tile':'N'},{'index':6,'tile':'N'}],'nuki':[0,1,0]}",
        Position.of(
            TestRecords.scene(
                TestRecords.lastThreePlayerRound()
                    .hand(0, "11m234p789s44555z")
                    .hand(1, "19m147p258s12356z")
                    .draws("6747z2s1m")
                    .rinshan("6z")
                    .indicator("3z"),
                "1:NUKI"),
            0,
            3)
      }
    };
  }

  /**
   * 増やすのは早い巡目、取り消すのは遅い北抜きにする。取り消して余った北は、手牌の変更に使える。変えた後の待ちが北なら、同じ巡の北抜きを
   * 残して振聴にはしない。
   */
  @Test(dataProvider = "placements")
  public void anEditedCountIsTheRealOne(Position recorded, String edits, Position real) {
    Assert.assertEquals(recorded.input(edits), real.input("{}"));
  }

  /** 数を変えられた局面では、手牌・河・副露・ドラは変わらず、山の残りだけが、増やした数だけ減る。 */
  @Test
  public void onlyTheKitaAndTheWallChange() {
    LoadedRecord record = TestRecords.load(Variant.TENHOU_3P, 1);
    var ws = new RuleWorkspace(record.variant());
    int changed = 0;
    List<ReadDocument.Step> decisions = Position.decisions(record);
    for (int index = 0; index < decisions.size(); index += 5) {
      var position = new Position(record, decisions.get(index));
      LocatedDecision located = position.located();
      TableView before = located.table();
      for (int seat = 0; seat < before.players().size(); seat++)
        for (int count = 0; count <= Tiles.COPIES; count++) {
          List<Integer> counts =
              new ArrayList<>(before.players().stream().map(PlayerState::nuki).toList());
          int change = count - counts.set(seat, count);
          SeatRound round;
          try {
            ScenarioEdits edits = position.query("{'nuki':" + counts + "}", null).edits();
            round = NukiSearch.find(located.round(), EditChecker.check(located, edits), ws);
          } catch (ReviewerException refused) {
            Assert.assertEquals(refused.code(), ErrorCode.INVALID_EDIT, refused.getMessage());
            continue;
          }
          changed++;
          TableView after = CalledTable.of(round.replay(ws).view(), before);
          Assert.assertEquals(after.remaining(), before.remaining() - change);
          Assert.assertEquals(after.dora(), before.dora());
          for (int player = 0; player < counts.size(); player++) {
            PlayerState was = before.players().get(player);
            PlayerState is = after.players().get(player);
            Assert.assertEquals(is.nuki(), counts.get(player).intValue());
            Assert.assertEquals(is.river(), was.river());
            Assert.assertEquals(is.melds(), was.melds());
            Assert.assertEquals(tiles(is), tiles(was));
          }
        }
    }
    Assert.assertTrue(changed > 500, changed + " changes were possible.");
  }

  @DataProvider
  public Object[][] impossible() {
    LoadedRecord robbed =
        TestRecords.scene(
            TestRecords.lastThreePlayerRound().hand(1, "123456789p123s4z").draws("54z"), "0:NUKI");
    return new Object[][] {
      {TURN, "[5,0,0]", "edits.nuki[0]: the kita count must be between 0 and 4."},
      {TURN, "[2,1,2]", "edits.nuki[2]: more copies of N would be visible than the 4 in the set."},
      {Position.of(TURN.record(), 0, 0), "[0,1,0]", "edits.nuki[1]: this seat has no draw"},
      {Position.last(TURN.record()), "[1,1,0]", "that leaves enough live wall"},
      {Position.of(robbed, 1, 0), "[0,0,0]", "edits.nuki[0]: a kita cannot be taken back before"}
    };
  }

  @Test(dataProvider = "impossible")
  public void anImpossibleCountIsNamed(Position position, String counts, String problem) {
    ReviewerException refused =
        TestReviewer.refused(
            ErrorCode.INVALID_EDIT, () -> position.input("{'nuki':" + counts + "}"));
    Assert.assertTrue(refused.getMessage().contains(problem), refused.getMessage());
  }

  private static List<String> tiles(PlayerState player) {
    return Stream.concat(player.hand().stream(), Stream.ofNullable(player.draw()))
        .sorted()
        .toList();
  }
}
