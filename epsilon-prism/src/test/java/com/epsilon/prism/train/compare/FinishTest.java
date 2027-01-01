package com.epsilon.prism.train.compare;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;

import com.epsilon.mahjong.rules.Variant;
import java.util.Arrays;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** 局の終わり方の区分を、四麻と三麻で確かめる。 */
public final class FinishTest {

  /** 自分のツモ和了のうち、いちばん安い物。 */
  private static final int WIN = 0;

  /** 満貫の基本点。 */
  private static final int MANGAN = 2000;

  /** 残り牌の数の、大きな方の例。 */
  private static final int START = 50;

  @DataProvider
  public Object[][] variants() {
    return Arrays.stream(Variant.values()).map(v -> new Object[] {v}).toArray(Object[][]::new);
  }

  @Test
  public void theNumberOfClassesFollowsTheSeats() {
    assertEquals(Finish.of(Variant.TENHOU_4P).classes(), new int[] {59, 9, 8});
    assertEquals(Finish.of(Variant.TENHOU_3P).classes(), new int[] {45, 9, 8});
  }

  /** 和了の見え方。区分の番号の順に並べる。 */
  private enum Win {
    OWN_DRAWN(true, true, false),
    OWN_RON(true, false, false),
    DEALT_IN(false, false, true),
    OTHER_DRAWN(false, true, false),
    OTHER_RON(false, false, false);

    private final boolean own;
    private final boolean drawn;
    private final boolean dealtIn;

    Win(boolean own, boolean drawn, boolean dealtIn) {
      this.own = own;
      this.drawn = drawn;
      this.dealtIn = dealtIn;
    }
  }

  /** 和了の区分は、見え方と相手で分かれ、その中では点の安い順に並ぶ。満貫と、満貫に届かない和了は混ざらない。 */
  @Test(dataProvider = "variants")
  public void winsAreNumberedByTheWinnerAndThenByTheirValue(Variant variant) {
    int[] bases = {240, 320, 480, 640, 960, 1280, 1920, MANGAN, 3000, 4000, 6000, 8000};
    var finish = Finish.of(variant);
    int next = 0;
    for (var win : Win.values()) {
      int first = win.own ? 0 : 1;
      int seats = win.own ? 1 : variant.seats();
      for (int from = first; from < seats; from++) {
        int last = finish.win(from, bases[0], win.drawn, win.dealtIn);
        assertEquals(last, next, win.name());
        for (int base : bases) {
          int kind = finish.win(from, base, win.drawn, win.dealtIn);
          assertTrue(kind == last + 1 || kind == last && base != MANGAN, win + " of " + base);
          last = kind;
        }
        next = last + 1;
      }
    }
    int drawnGames = 2 * variant.seats() + 1;
    assertEquals(next, finish.classes()[0] - drawnGames);
  }

  /** 四人打ちは満貫より下を、三人打ちは満貫より上を、細かく分ける。 */
  @Test
  public void eachRuleGradesItsCommonWinsFinely() {
    assertEquals(grade(Variant.TENHOU_4P, MANGAN), 4);
    assertEquals(grade(Variant.TENHOU_4P, 8000), 6);
    assertEquals(grade(Variant.TENHOU_3P, MANGAN), 3);
    assertEquals(grade(Variant.TENHOU_3P, 4000), 5);
    assertEquals(grade(Variant.TENHOU_3P, 8000), 6);
  }

  private static int grade(Variant variant, int base) {
    return Finish.of(variant).win(0, base, true, false);
  }

  /** 1 巡は席の数だけの牌なので、同じ巡数なら四麻でも三麻でも同じ区分になる。 */
  @Test(dataProvider = "variants")
  public void turnsAreCountedPerSeat(Variant variant) {
    int[] classes = {0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 7, 7};
    for (int turns = 0; turns < classes.length; turns++) {
      int drawn = turns * variant.seats();
      assertEquals(answers(variant, WIN, Finish.NEVER, START - drawn)[2], classes[turns]);
      if (turns == 0) continue;
      int half = drawn - variant.seats() / 2;
      assertEquals(answers(variant, WIN, Finish.NEVER, START - half)[2], classes[turns]);
      assertEquals(answers(variant, WIN, Finish.NEVER, START - half + 1)[2], classes[turns - 1]);
    }
  }

  /** 聴牌の記録が無くても、和了した席と聴牌で流局した席は聴牌していたと分かる。 */
  @Test(dataProvider = "variants")
  public void aSeatWithoutARecordedReadyHandIsReadyWhenTheHandShowsIt(Variant variant) {
    int seats = variant.seats();
    int last = Finish.of(variant).classes()[0] - 1;
    int never = Finish.of(variant).classes()[1] - 1;
    int left = START - 3 * seats;
    assertEquals(answers(variant, WIN, Finish.NEVER, left), new byte[] {WIN, 0, 3});
    int ready = last - 2 * seats;
    assertEquals(answers(variant, ready, Finish.NEVER, left), new byte[] {(byte) ready, 3, 3});
    int notReady = last - seats;
    for (int kind : new int[] {notReady, last}) {
      byte[] expected = {(byte) kind, (byte) never, 3};
      assertEquals(answers(variant, kind, Finish.NEVER, left), expected);
    }
    byte[] recorded = answers(variant, notReady, START - 2 * seats, left);
    assertEquals(recorded, new byte[] {(byte) notReady, 2, 3});
  }

  private static byte[] answers(Variant variant, int kind, int tenpai, int left) {
    var answers = new byte[Finish.QUESTIONS];
    Finish.of(variant).write(kind, START, tenpai, left, answers, 0);
    return answers;
  }
}
