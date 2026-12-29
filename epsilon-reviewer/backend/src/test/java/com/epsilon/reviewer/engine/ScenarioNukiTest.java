package com.epsilon.reviewer.engine;

import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.action.Meld;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.engine.SeatTable;
import com.epsilon.mahjong.engine.TurnEvent;
import com.epsilon.mahjong.record.RecordEvent;
import com.epsilon.mahjong.record.RecordEvent.AddedKan;
import com.epsilon.mahjong.record.RecordEvent.Call;
import com.epsilon.mahjong.record.RecordEvent.ClosedKan;
import com.epsilon.mahjong.record.RecordEvent.Discard;
import com.epsilon.mahjong.record.RecordEvent.DoraReveal;
import com.epsilon.mahjong.record.RecordEvent.Draw;
import com.epsilon.mahjong.record.RecordEvent.Nuki;
import com.epsilon.mahjong.record.RecordEvent.RiichiAccepted;
import com.epsilon.mahjong.record.RecordedGame;
import com.epsilon.mahjong.record.RecordedRound;
import com.epsilon.mahjong.record.RoundResult;
import com.epsilon.mahjong.rules.RoundStart;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.score.RiichiState;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.reviewer.engine.load.LoadedRecord;
import com.epsilon.reviewer.engine.load.TestRecords;
import com.epsilon.reviewer.engine.scenario.DecisionLocator;
import com.epsilon.reviewer.engine.scenario.HandEdit;
import com.epsilon.reviewer.engine.scenario.LocatedDecision;
import com.epsilon.reviewer.engine.scenario.RewrittenRound;
import com.epsilon.reviewer.engine.scenario.RiverEdit;
import com.epsilon.reviewer.engine.scenario.RoundRewriter;
import com.epsilon.reviewer.engine.scenario.ScenarioAnswer;
import com.epsilon.reviewer.engine.scenario.ScenarioEdits;
import com.epsilon.reviewer.engine.scenario.ScenarioEngine;
import com.epsilon.reviewer.engine.scenario.ScenarioWarning;
import com.epsilon.reviewer.engine.scenario.ScenarioWarning.Code;
import com.epsilon.reviewer.engine.view.TileCode;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.json.Json;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.google.gson.JsonSyntaxException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import org.testng.Assert;
import org.testng.annotations.Test;

/** 三人打ちもしもの北抜き編集、最小変更リライト、全 13 種の副作用警告、および物理的制約のテスト。 */
public class ScenarioNukiTest {
  private static final Variant SANMA = Variant.TENHOU_3P;
  private static final int[] SCORES_3P = {35000, 35000, 35000};
  private static final int N0 = Tiles.physicalId(Tiles.PEI, 0);
  private static final int N1 = Tiles.physicalId(Tiles.PEI, 1);
  private static final int N2 = Tiles.physicalId(Tiles.PEI, 2);
  private static final int N3 = Tiles.physicalId(Tiles.PEI, 3);
  private static final int TENPAI_SOUZU_START = 72;

  /** 三人打ちの 108 枚から、重複なく物理 ID を払い出すテスト用ヘルパー。 */
  private static final class Pool {
    private final Set<Integer> used = new HashSet<>();

    Pool reserve(int... ids) {
      for (int id : ids) Assert.assertTrue(used.add(id), "duplicate tile " + id);
      return this;
    }

    Pool reserve(int[][] deal) {
      for (int[] hand : deal) reserve(hand);
      return this;
    }

    int take(int id) {
      Assert.assertTrue(used.add(id), "tile already used: " + id);
      return id;
    }

    int next() {
      for (int id = 0; id < Tiles.PHYSICAL_IDS; id++) {
        if (!SANMA.tiles().contains(id) || Tiles.kind(id) == Tiles.PEI || used.contains(id)) continue;
        used.add(id);
        return id;
      }
      throw new AssertionError("no non-north tile left");
    }

    int nextDistinctDiscard() {
      // 他家が持たない字牌を優先してツモ切り用に返す（誤ってポン・ロン応答が発生するのを防ぐ）。
      for (int kind = Tiles.TON; kind <= Tiles.CHUN; kind++) {
        if (kind == Tiles.PEI) continue;
        int id = Tiles.physicalId(kind, 0);
        if (!used.contains(id)) {
          used.add(id);
          return id;
        }
      }
      return next();
    }

    int[] fill(int count) {
      int[] hand = new int[count];
      for (int i = 0; i < count; i++) hand[i] = next();
      return hand;
    }

    int[][] dealWith(int[] seat0, int[] seat1, int[] seat2) {
      int[][] presets = {seat0, seat1, seat2};
      int[][] deal = new int[3][];
      for (int s = 0; s < 3; s++) {
        if (presets[s] != null) {
          for (int id : presets[s]) take(id);
        }
      }
      for (int s = 0; s < 3; s++) {
        int[] preset = presets[s];
        if (preset == null) {
          deal[s] = fill(13);
        } else {
          int[] out = Arrays.copyOf(preset, 13);
          for (int i = preset.length; i < 13; i++) out[i] = next();
          deal[s] = out;
        }
      }
      return deal;
    }
  }

  /** 1s2s3s4s5s6s7s8s9s 9s 9s 1s 1s 的な、すぐに立直できる聴牌手牌（北不使用）。 */
  private static int[] tenpaiHand() {
    return new int[] {
      TENPAI_SOUZU_START,
      TENPAI_SOUZU_START + 4,
      TENPAI_SOUZU_START + 8,
      TENPAI_SOUZU_START + 12,
      TENPAI_SOUZU_START + 16,
      TENPAI_SOUZU_START + 20,
      TENPAI_SOUZU_START + 24,
      TENPAI_SOUZU_START + 25,
      TENPAI_SOUZU_START + 26,
      TENPAI_SOUZU_START + 28,
      TENPAI_SOUZU_START + 29,
      TENPAI_SOUZU_START + 32,
      TENPAI_SOUZU_START + 33
    };
  }

  private static LoadedRecord sanma(int[][] deal, int indicator, RecordEvent... events) {
    var start = new RoundStart(SANMA, 0, 0, 0, SCORES_3P);
    var round =
        new RecordedRound(
            start, deal, indicator, List.of(events), RoundResult.drawWithoutDetails(new int[3]));
    var meta =
        new RecordedGame.Meta("synthetic-3p", RecordedGame.Source.MJAI, List.of("A", "B", "C"));
    return TestRecords.unchecked(new RecordedGame(SANMA, List.of(round), SCORES_3P, meta));
  }

  private static ScenarioEdits nuki(int... counts) {
    List<Integer> list = new ArrayList<>(counts.length);
    for (int count : counts) list.add(count);
    return new ScenarioEdits(null, null, null, null, null, null, list);
  }

  private static ScenarioAnswer eval(LoadedRecord record, int seat, int ordinal, ScenarioEdits e) {
    LocatedDecision decision = DecisionLocator.findNth(record, 0, seat, ordinal, null);
    var policy = new RecordingPolicy(SANMA);
    return ScenarioEngine.evaluate(record, decision, e, null, policy);
  }

  private static List<ScenarioWarning> warnings(
      LoadedRecord record, int seat, int ordinal, ScenarioEdits e) {
    return eval(record, seat, ordinal, e).warnings();
  }

  private static boolean hasWarning(List<ScenarioWarning> list, Code code, Integer seat) {
    return list.stream().anyMatch(w -> w.code() == code && Objects.equals(w.seat(), seat));
  }

  private static SeatTable replay(LoadedRecord record, int seat, int ordinal, ScenarioEdits e) {
    LocatedDecision decision = DecisionLocator.findNth(record, 0, seat, ordinal, null);
    RewrittenRound round = RoundRewriter.apply(record.rounds().get(0), decision, e);
    var table = new SeatTable(record.game().variant(), seat);
    table.startScenario(
        round.round(),
        round.honba(),
        round.kyotaku(),
        round.scores(),
        round.hand(),
        round.indicator());
    var ws = new RuleWorkspace(record.game().variant());
    for (RecordEvent event : round.events()) event.applyTo(table, ws);
    return table;
  }

  /** 通常の他家 +1 と自家 +1 は副作用なし。北抜き数・残り山だけが変わる。 */
  @Test
  public void normalAddForOpponentAndSelfProducesNoWarnings() {
    Pool pool = new Pool();
    int[][] deal = pool.dealWith(null, null, null);
    int ind = pool.next();
    int d0 = pool.next(), d1 = pool.next(), d2 = pool.next(), d3 = pool.next();
    LoadedRecord record =
        sanma(
            deal,
            ind,
            new Draw(0, d0),
            new Discard(0, d0, true, false),
            new Draw(1, d1),
            new Discard(1, d1, true, false),
            new Draw(2, d2),
            new Discard(2, d2, true, false),
            new Draw(0, d3),
            new Discard(0, d3, true, false));
    ScenarioAnswer oppAnswer = eval(record, 0, 1, nuki(0, 1, 0));
    Assert.assertTrue(oppAnswer.warnings().isEmpty(), oppAnswer.warnings().toString());
    SeatTable oppTable = replay(record, 0, 1, nuki(0, 1, 0));
    Assert.assertEquals(oppTable.view().nuki(1), 1);
    Assert.assertEquals(oppTable.view().liveLeft(), SANMA.liveWall() - 5);

    ScenarioAnswer selfAnswer = eval(record, 0, 1, nuki(1, 0, 0));
    Assert.assertTrue(selfAnswer.warnings().isEmpty(), selfAnswer.warnings().toString());
    SeatTable selfTable = replay(record, 0, 1, nuki(1, 0, 0));
    Assert.assertEquals(selfTable.view().nuki(0), 1);
    Assert.assertEquals(selfTable.view().liveLeft(), SANMA.liveWall() - 5);
    Assert.assertFalse(selfTable.view().last().rinshan());
  }

  /** 自家が配牌に持っていた北を後から抜いた場合、削除しても最終手牌とツモ切りが保たれる。 */
  @Test
  public void removingHeldNorthForSelfPreservesHandAndTsumogiri() {
    Pool pool = new Pool();
    int[][] deal = pool.dealWith(new int[] {N0}, null, null);
    int ind = pool.next();
    int d0 = pool.next(), d1 = pool.next(), d2 = pool.next();
    int x = pool.next(), r = pool.next(), d4 = pool.next(), d5 = pool.next(), d6 = pool.next();
    LoadedRecord record =
        sanma(
            deal,
            ind,
            new Draw(0, d0),
            new Discard(0, d0, true, false),
            new Draw(1, d1),
            new Discard(1, d1, true, false),
            new Draw(2, d2),
            new Discard(2, d2, true, false),
            new Draw(0, x),
            new Nuki(0, N0),
            new Draw(0, r),
            new Discard(0, r, true, false),
            new Draw(1, d4),
            new Discard(1, d4, true, false),
            new Draw(2, d5),
            new Discard(2, d5, true, false),
            new Draw(0, d6),
            new Discard(0, d6, true, false));
    LocatedDecision decision = DecisionLocator.findNth(record, 0, 0, 3, null);
    List<String> origHand = decision.table().players().get(0).hand();
    String origDraw = decision.table().players().get(0).draw();
    RewrittenRound rewritten = RoundRewriter.apply(record.rounds().get(0), decision, nuki(0, 0, 0));
    Assert.assertEquals(rewritten.table().players().get(0).hand(), origHand);
    Assert.assertEquals(rewritten.table().players().get(0).draw(), origDraw);
    Assert.assertEquals(rewritten.table().players().get(0).nuki(), 0);
    Assert.assertEquals(rewritten.table().remaining(), decision.table().remaining() + 1);
    SeatTable table = replay(record, 0, 3, nuki(0, 0, 0));
    Assert.assertEquals(table.view().nuki(0), 0);
    Assert.assertTrue(table.view().holds(x));
    Assert.assertTrue(table.view().holds(d6));
    Assert.assertEquals(rewritten.events().getLast(), new Draw(0, d6));
    Assert.assertEquals(table.view().last().kind(), TurnEvent.Kind.DRAW);
    Assert.assertEquals(table.view().last().tile(), Tiles.kind(d6));
    Assert.assertFalse(table.view().last().rinshan());
  }

  /** 上家が立直している局で、上家の北を +1 / -1 しても上家の一発は維持される。 */
  @Test
  public void editingUpperSeatKitaAroundRiichiKeepsUpperSeatIppatsu() {
    Pool pool = new Pool();
    int[][] deal = pool.dealWith(null, null, tenpaiHand());
    int ind = pool.next();
    int d0 = pool.next(), d1 = pool.next(), d2 = pool.next();
    int d3 = pool.next(), d4 = pool.next(), r = pool.next(), d6 = pool.next();
    pool.take(N0);
    LoadedRecord record =
        sanma(
            deal,
            ind,
            new Draw(0, d0),
            new Discard(0, d0, true, false),
            new Draw(1, d1),
            new Discard(1, d1, true, false),
            new Draw(2, d2),
            new Discard(2, d2, true, false),
            new Draw(0, d3),
            new Discard(0, d3, true, false),
            new Draw(1, d4),
            new Discard(1, d4, true, false),
            new Draw(2, N0),
            new Nuki(2, N0),
            new Draw(2, r),
            new Discard(2, r, true, true),
            new RiichiAccepted(2),
            new Draw(0, d6),
            new Discard(0, d6, true, false));
    List<ScenarioWarning> addWarnings = warnings(record, 0, 2, nuki(0, 0, 2));
    Assert.assertFalse(hasWarning(addWarnings, Code.IPPATSU_LOST, 2), addWarnings.toString());
    Assert.assertTrue(replay(record, 0, 2, nuki(0, 0, 2)).view().ippatsu(2));

    List<ScenarioWarning> subWarnings = warnings(record, 0, 2, nuki(0, 0, 0));
    Assert.assertFalse(hasWarning(subWarnings, Code.IPPATSU_LOST, 2), subWarnings.toString());
    Assert.assertTrue(replay(record, 0, 2, nuki(0, 0, 0)).view().ippatsu(2));
  }

  /** 北抜き -1 と手牌 -> N、および手牌 N -> 他牌 と北抜き +1 の同時編集が通る。 */
  @Test
  public void combinedNukiAndHandEditsReuseNorthCopies() {
    Pool pool = new Pool();
    int[][] deal = pool.dealWith(new int[] {N0, N1, N2}, null, null);
    int ind = pool.next();
    int d0 = pool.next(), r = pool.next(), d2 = pool.next(), d3 = pool.next();
    pool.take(N3);
    LoadedRecord record =
        sanma(
            deal,
            ind,
            new Draw(0, d0),
            new Discard(0, d0, true, false),
            new Draw(1, N3),
            new Nuki(1, N3),
            new Draw(1, r),
            new Discard(1, r, true, false),
            new Draw(2, d2),
            new Discard(2, d2, true, false),
            new Draw(0, d3),
            new Discard(0, d3, true, false));
    LocatedDecision dec = DecisionLocator.findNth(record, 0, 0, 1, null);
    int nonNorthIndex = 0;
    while (dec.table().players().get(0).hand().get(nonNorthIndex).equals("N")) nonNorthIndex++;
    ScenarioEdits swapIn =
        new ScenarioEdits(
            null, null, List.of(new HandEdit(nonNorthIndex, "N")), null, null, null, List.of(0, 0, 0));
    Assert.assertTrue(eval(record, 0, 1, swapIn).warnings().isEmpty());

    int nHandIndex = dec.table().players().get(0).hand().indexOf("N");
    ScenarioEdits swapOut =
        new ScenarioEdits(
            null, null, List.of(new HandEdit(nHandIndex, "9s")), null, null, null, List.of(1, 1, 0));
    Assert.assertTrue(eval(record, 0, 1, swapOut).warnings().isEmpty());
  }

  /** 第一巡で自家 +1 すると FIRST_TURN_LOST と RINSHAN_GAINED が出る。 */
  @Test
  public void firstTurnAddReportsFirstTurnLostAndRinshanGained() {
    Pool pool = new Pool();
    int[][] deal = pool.dealWith(null, null, null);
    int ind = pool.next();
    int d0 = pool.next();
    LoadedRecord record = sanma(deal, ind, new Draw(0, d0), new Discard(0, d0, true, false));
    List<ScenarioWarning> w = warnings(record, 0, 0, nuki(1, 0, 0));
    Assert.assertTrue(hasWarning(w, Code.FIRST_TURN_LOST, null), w.toString());
    Assert.assertTrue(hasWarning(w, Code.RINSHAN_GAINED, null), w.toString());
  }

  /** 自家が第一巡に抜いた北を -1 すると FIRST_TURN_GAINED と RINSHAN_LOST が出る。 */
  @Test
  public void firstTurnRemoveReportsFirstTurnGainedAndRinshanLost() {
    Pool pool = new Pool();
    int[][] deal = pool.dealWith(null, null, null);
    int ind = pool.next();
    int d0 = pool.next();
    pool.take(N0);
    LoadedRecord record =
        sanma(deal, ind, new Draw(0, N0), new Nuki(0, N0), new Draw(0, d0), new Discard(0, d0, true, false));
    List<ScenarioWarning> w = warnings(record, 0, 1, nuki(0, 0, 0));
    Assert.assertTrue(hasWarning(w, Code.FIRST_TURN_GAINED, null), w.toString());
    Assert.assertTrue(hasWarning(w, Code.RINSHAN_LOST, null), w.toString());
  }

  /** 両立直している東家の前に +1 すると DOUBLE_RIICHI_LOST が出る。 */
  @Test
  public void doubleRiichiLostWhenInsertingBeforeFirstTurnRiichi() {
    Pool pool = new Pool();
    int[][] deal = pool.dealWith(tenpaiHand(), null, null);
    int ind = pool.next();
    int d0 = pool.next(), d1 = pool.next();
    LoadedRecord record =
        sanma(
            deal,
            ind,
            new Draw(0, d0),
            new Discard(0, d0, true, true),
            new RiichiAccepted(0),
            new Draw(1, d1),
            new Discard(1, d1, true, false));
    List<ScenarioWarning> w = warnings(record, 1, 0, nuki(1, 0, 0));
    Assert.assertTrue(hasWarning(w, Code.DOUBLE_RIICHI_LOST, 0), w.toString());
    Assert.assertEquals(replay(record, 1, 0, nuki(1, 0, 0)).view().riichi(0), RiichiState.RIICHI);
  }

  /** 第一巡の北抜きが邪魔して通常立直になっていた席の北を -1 すると DOUBLE_RIICHI_GAINED が出る。 */
  @Test
  public void doubleRiichiGainedWhenRemovingFirstTurnKita() {
    Pool pool = new Pool();
    int d0 = pool.nextDistinctDiscard();
    int d1 = pool.nextDistinctDiscard();
    int d2 = pool.nextDistinctDiscard();
    int[][] deal = pool.dealWith(null, tenpaiHand(), null);
    int ind = pool.next();
    pool.take(N0);
    LoadedRecord record =
        sanma(
            deal,
            ind,
            new Draw(0, N0),
            new Nuki(0, N0),
            new Draw(0, d0),
            new Discard(0, d0, true, false),
            new Draw(1, d1),
            new Discard(1, d1, true, true),
            new RiichiAccepted(1),
            new Draw(2, d2),
            new Discard(2, d2, true, false));
    List<ScenarioWarning> w = warnings(record, 2, 0, nuki(0, 0, 0));
    Assert.assertTrue(hasWarning(w, Code.DOUBLE_RIICHI_GAINED, 1), w.toString());
    Assert.assertEquals(
        replay(record, 2, 0, nuki(0, 0, 0)).view().riichi(1), RiichiState.DOUBLE_RIICHI);
  }

  /** 一発中に南家へ +1 すると IPPATSU_LOST、一発を消した南家の北抜きを -1 すると IPPATSU_GAINED が出る。 */
  @Test
  public void ippatsuLostAndGained() {
    Pool pool = new Pool();
    int[][] deal = pool.dealWith(tenpaiHand(), null, null);
    int ind = pool.next();
    int d0 = pool.next(), d1 = pool.next();
    LoadedRecord recordLost =
        sanma(
            deal,
            ind,
            new Draw(0, d0),
            new Discard(0, d0, true, true),
            new RiichiAccepted(0),
            new Draw(1, d1),
            new Discard(1, d1, true, false));
    List<ScenarioWarning> lost = warnings(recordLost, 1, 0, nuki(0, 1, 0));
    Assert.assertTrue(hasWarning(lost, Code.IPPATSU_LOST, 0), lost.toString());

    Pool pool2 = new Pool();
    int[][] deal2 = pool2.dealWith(tenpaiHand(), null, null);
    int ind2 = pool2.next();
    int e0 = pool2.next(), e1 = pool2.next();
    pool2.take(N0);
    LoadedRecord recordGained =
        sanma(
            deal2,
            ind2,
            new Draw(0, e0),
            new Discard(0, e0, true, true),
            new RiichiAccepted(0),
            new Draw(1, N0),
            new Nuki(1, N0),
            new Draw(1, e1),
            new Discard(1, e1, true, false));
    List<ScenarioWarning> gained = warnings(recordGained, 1, 1, nuki(0, 0, 0));
    Assert.assertTrue(hasWarning(gained, Code.IPPATSU_GAINED, 0), gained.toString());
  }

  /** 山の残りが 1 -> 0 で HAITEI_GAINED、0 -> 1 で HAITEI_LOST が出る。 */
  @Test
  public void haiteiGainedAndLost() {
    Pool pool = new Pool();
    int[][] deal = pool.dealWith(null, null, null);
    int ind = pool.next();
    List<RecordEvent> events = new ArrayList<>();
    for (int turn = 0; turn < 54; turn++) {
      int seat = turn % 3;
      int id = pool.next();
      events.add(new Draw(seat, id));
      events.add(new Discard(seat, id, true, false));
    }
    LoadedRecord oneLeft = sanma(deal, ind, events.toArray(RecordEvent[]::new));
    List<ScenarioWarning> gained = warnings(oneLeft, 2, 17, nuki(1, 0, 0));
    Assert.assertTrue(hasWarning(gained, Code.HAITEI_GAINED, null), gained.toString());

    Pool pool2 = new Pool();
    int[][] deal2 = pool2.dealWith(null, null, null);
    int ind2 = pool2.next();
    pool2.take(N0);
    List<RecordEvent> zeroEvents = new ArrayList<>();
    for (int turn = 0; turn < 54; turn++) {
      int seat = turn % 3;
      if (seat == 0 && turn == 0) {
        zeroEvents.add(new Draw(0, N0));
        zeroEvents.add(new Nuki(0, N0));
      }
      int id = pool2.next();
      zeroEvents.add(new Draw(seat, id));
      zeroEvents.add(new Discard(seat, id, true, false));
    }
    LoadedRecord zeroLeft = sanma(deal2, ind2, zeroEvents.toArray(RecordEvent[]::new));
    List<ScenarioWarning> lost = warnings(zeroLeft, 2, 17, nuki(0, 0, 0));
    Assert.assertTrue(hasWarning(lost, Code.HAITEI_LOST, null), lost.toString());
  }

  /** 保留槓ドラ表示牌が北抜き直後にあった場合、削除すると KAN_DORA_SHIFTED が報告される。 */
  @Test
  public void removingNukiWithDeferredKanDoraReportsKanDoraShifted() {
    Pool pool = new Pool();
    int d0 = pool.nextDistinctDiscard();
    int r = pool.nextDistinctDiscard();
    int d2 = pool.nextDistinctDiscard();
    int kanDora = pool.nextDistinctDiscard();
    int[][] deal =
        pool.dealWith(
            new int[] {55},
            new int[] {52, 53, 54},
            new int[] {0, 1, 32, 36, 40, 48, 60, 68, 72, 80, 88, 96, 104});
    int ind = pool.next();
    pool.take(N0);
    int daiminkan =
        Meld.daiminkan(Tiles.P5, Meld.RelativeSource.KAMICHA, Meld.AkaSource.CONSUMED_HAND_TILE)
            .id();
    LoadedRecord record =
        sanma(
            deal,
            ind,
            new Draw(0, d0),
            new Discard(0, 55, false, false),
            new Call(1, daiminkan, List.of(52, 53, 54)),
            new Draw(1, N0),
            new Nuki(1, N0),
            new DoraReveal(kanDora),
            new Draw(1, r),
            new Discard(1, r, true, false),
            new Draw(2, d2),
            new Discard(2, d2, true, false));
    List<ScenarioWarning> w = warnings(record, 2, 0, nuki(0, 0, 0));
    Assert.assertTrue(hasWarning(w, Code.KAN_DORA_SHIFTED, null), w.toString());
  }

  /** ハード制約（四人打ち、範囲外、北 5 枚、山切れ、未ツモ、応答中の北抜き削除、配列長不一致）を拒む。 */
  @Test
  public void hardConstraintsAreRejected() {
    LoadedRecord fourPlayer = TestRounds.chankanRound();
    LocatedDecision fourDec = DecisionLocator.findNth(fourPlayer, 0, 2, 0, null);
    ReviewerException fourErr =
        Assert.expectThrows(
            ReviewerException.class,
            () -> RoundRewriter.apply(fourPlayer.rounds().get(0), fourDec, nuki(1, 0, 0, 0)));
    Assert.assertEquals(fourErr.code(), ErrorCode.INVALID_EDIT);

    Pool pool = new Pool();
    int[][] deal = pool.dealWith(null, null, null);
    int ind = pool.next();
    int d0 = pool.next();
    LoadedRecord opening = sanma(deal, ind, new Draw(0, d0), new Discard(0, d0, true, false));
    LocatedDecision openDec = DecisionLocator.findNth(opening, 0, 0, 0, null);

    ReviewerException lenErr =
        Assert.expectThrows(
            ReviewerException.class,
            () -> RoundRewriter.apply(opening.rounds().get(0), openDec, nuki(0, 0)));
    Assert.assertEquals(lenErr.code(), ErrorCode.INVALID_REQUEST);

    Assert.assertEquals(
        Assert.expectThrows(
                ReviewerException.class,
                () -> RoundRewriter.apply(opening.rounds().get(0), openDec, nuki(5, 0, 0)))
            .code(),
        ErrorCode.INVALID_EDIT);
    Assert.assertEquals(
        Assert.expectThrows(
                ReviewerException.class,
                () -> RoundRewriter.apply(opening.rounds().get(0), openDec, nuki(-1, 0, 0)))
            .code(),
        ErrorCode.INVALID_EDIT);

    Assert.assertEquals(
        Assert.expectThrows(
                ReviewerException.class,
                () -> RoundRewriter.apply(opening.rounds().get(0), openDec, nuki(0, 1, 0)))
            .code(),
        ErrorCode.INVALID_EDIT);

    Pool fullPool = new Pool();
    int[][] fullDeal = fullPool.dealWith(new int[] {N0, N1, N2, N3}, null, null);
    int fullInd = fullPool.next();
    int fd0 = fullPool.next();
    LoadedRecord fourNorthsInHand =
        sanma(fullDeal, fullInd, new Draw(0, fd0), new Discard(0, fd0, true, false));
    LocatedDecision fullDec = DecisionLocator.findNth(fourNorthsInHand, 0, 0, 0, null);
    Assert.assertEquals(
        Assert.expectThrows(
                ReviewerException.class,
                () ->
                    RoundRewriter.apply(fourNorthsInHand.rounds().get(0), fullDec, nuki(1, 0, 0)))
            .code(),
        ErrorCode.INVALID_EDIT);

    Pool ronPool = new Pool();
    int[][] ronDeal =
        ronPool.dealWith(
            null, new int[] {0, 1, 32, 36, 68, 72, 104, 108, 112, 116, 124, 128, 132}, null);
    int ronInd = ronPool.next();
    int rd0 = ronPool.next();
    int rd1 = ronPool.next();
    ronPool.take(N0);
    LoadedRecord response =
        sanma(
            ronDeal,
            ronInd,
            new Draw(0, N0),
            new Nuki(0, N0),
            new Draw(0, rd0),
            new Discard(0, rd0, true, false),
            new Draw(1, rd1),
            new Discard(1, rd1, true, false));
    LocatedDecision respDec = DecisionLocator.findNth(response, 0, 1, 0, null);
    Assert.assertEquals(respDec.kind(), LocatedDecision.Kind.RESPONSE);
    Assert.assertEquals(
        Assert.expectThrows(
                ReviewerException.class,
                () -> RoundRewriter.apply(response.rounds().get(0), respDec, nuki(0, 0, 0)))
            .code(),
        ErrorCode.INVALID_EDIT);

    Pool wallPool = new Pool();
    int[][] wallDeal = wallPool.dealWith(null, null, null);
    int wallInd = wallPool.next();
    List<RecordEvent> exhaustion = new ArrayList<>();
    for (int turn = 0; turn < 55; turn++) {
      int seat = turn % 3;
      int id = wallPool.next();
      exhaustion.add(new Draw(seat, id));
      exhaustion.add(new Discard(seat, id, true, false));
    }
    LoadedRecord emptyWall = sanma(wallDeal, wallInd, exhaustion.toArray(RecordEvent[]::new));
    LocatedDecision lastDec = DecisionLocator.findNth(emptyWall, 0, 0, 18, null);
    Assert.assertEquals(lastDec.table().remaining(), 0);
    Assert.assertEquals(
        Assert.expectThrows(
                ReviewerException.class,
                () -> RoundRewriter.apply(emptyWall.rounds().get(0), lastDec, nuki(1, 0, 0)))
            .code(),
        ErrorCode.INVALID_EDIT);
  }

  /** ScenarioAnswerJson は警告が無いときは省略し、あるときは wire 名と席を書く。 */
  @Test
  public void scenarioAnswerJsonSerializesWarningsOnlyWhenPresent() {
    Pool pool = new Pool();
    int[][] deal = pool.dealWith(null, null, null);
    int ind = pool.next();
    int d0 = pool.next();
    LoadedRecord record = sanma(deal, ind, new Draw(0, d0), new Discard(0, d0, true, false));
    ScenarioAnswer plain = eval(record, 0, 0, nuki(0, 0, 0));
    JsonObject plainJson = JsonParser.parseString(Json.GSON.toJson(plain)).getAsJsonObject();
    Assert.assertFalse(plainJson.has("warnings"));

    ScenarioAnswer warned = eval(record, 0, 0, nuki(1, 0, 0));
    JsonObject warnedJson = JsonParser.parseString(Json.GSON.toJson(warned)).getAsJsonObject();
    JsonArray array = warnedJson.getAsJsonArray("warnings");
    Assert.assertTrue(array.size() >= 2);
    JsonObject first = array.get(0).getAsJsonObject();
    Assert.assertEquals(first.get("code").getAsString(), "first_turn_lost");
    Assert.assertFalse(first.has("seat"));
  }

  /** A01: nuki の省略と同値指定はどちらも履歴を変えず警告も出さない。 */
  @Test
  public void omittedAndIdenticalNukiAreNoOps() {
    Pool pool = new Pool();
    int[][] deal = pool.dealWith(null, null, null);
    int ind = pool.next();
    int d0 = pool.next(), d1 = pool.next(), d2 = pool.next(), d3 = pool.next();
    pool.take(N0);
    pool.take(N1);
    LoadedRecord record =
        sanma(
            deal,
            ind,
            new Draw(0, N0),
            new Nuki(0, N0),
            new Draw(0, d0),
            new Discard(0, d0, true, false),
            new Draw(1, d1),
            new Discard(1, d1, true, false),
            new Draw(2, N1),
            new Nuki(2, N1),
            new Draw(2, d2),
            new Discard(2, d2, true, false),
            new Draw(0, d3),
            new Discard(0, d3, true, false));
    LocatedDecision dec = DecisionLocator.findNth(record, 0, 0, 2, null);
    ScenarioEdits omitted = new ScenarioEdits(null, null, null, null, null, null, null);
    ScenarioEdits same = nuki(1, 0, 1);

    RewrittenRound rOmitted = RoundRewriter.apply(record.rounds().get(0), dec, omitted);
    RewrittenRound rSame = RoundRewriter.apply(record.rounds().get(0), dec, same);
    Assert.assertEquals(rSame.events(), rOmitted.events());
    Assert.assertEquals(rSame.table().remaining(), dec.table().remaining());
    Assert.assertTrue(eval(record, 0, 2, omitted).warnings().isEmpty());
    Assert.assertTrue(eval(record, 0, 2, same).warnings().isEmpty());
  }

  /** B02: 北 4 枚が全て見えている状態で、C の北抜きを先に解放してから A に割り当てられる。 */
  @Test
  public void crossSeatTransferWithFourNorthsVisibleReusesReleasedId() {
    Pool pool = new Pool();
    int[][] deal = pool.dealWith(new int[] {N0, N1}, null, null);
    int ind = pool.take(N2);
    int d0 = pool.next(), d1 = pool.next(), r = pool.next(), d3 = pool.next();
    pool.take(N3);
    LoadedRecord record =
        sanma(
            deal,
            ind,
            new Draw(0, d0),
            new Discard(0, N1, false, false),
            new Draw(1, d1),
            new Discard(1, d1, true, false),
            new Draw(2, N3),
            new Nuki(2, N3),
            new Draw(2, r),
            new Discard(2, r, true, false),
            new Draw(0, d3),
            new Discard(0, d3, true, false));
    LocatedDecision dec = DecisionLocator.findNth(record, 0, 0, 1, null);
    RewrittenRound rewritten = RoundRewriter.apply(record.rounds().get(0), dec, nuki(1, 0, 0));
    Assert.assertEquals(rewritten.table().players().get(0).nuki(), 1);
    Assert.assertEquals(rewritten.table().players().get(2).nuki(), 0);
    Assert.assertEquals(rewritten.table().remaining(), dec.table().remaining());
    long nukiEvents =
        rewritten.events().stream().filter(e -> e instanceof Nuki).count();
    Assert.assertEquals(nukiEvents, 1);
    Nuki added =
        (Nuki) rewritten.events().stream().filter(e -> e instanceof Nuki).findFirst().orElseThrow();
    Assert.assertEquals(added.seat(), 0);
    Assert.assertEquals(added.tile(), N3);
  }

  /** B04: 北 4 枚が全て見えている状態で、A 削除・手牌の北を河へ移動・B +1 の同時編集が守恒する。 */
  @Test
  public void simultaneousDeleteMoveHandNorthToRiverAndAddOpponentSucceeds() {
    Pool pool = new Pool();
    int[][] deal = pool.dealWith(new int[] {N1}, null, null);
    int ind = pool.take(N3);
    int d0 = pool.next(), r0 = pool.next(), d1 = pool.next(), d2 = pool.next(), d3 = pool.next();
    pool.take(N0);
    pool.take(N2);
    LoadedRecord record =
        sanma(
            deal,
            ind,
            new Draw(0, N0),
            new Nuki(0, N0),
            new Draw(0, r0),
            new Discard(0, r0, true, false),
            new Draw(1, d1),
            new Discard(1, d1, true, false),
            new Draw(2, N2),
            new Discard(2, N2, true, false),
            new Draw(0, d0),
            new Discard(0, d0, true, false),
            new Draw(1, d3),
            new Discard(1, d3, true, false));
    int replacementId = pool.next();
    String replacementTile = TileCode.of(Tiles.kind(replacementId), false);
    LoadedRecord recordSelf =
        sanma(
            deal,
            ind,
            new Draw(0, N0),
            new Nuki(0, N0),
            new Draw(0, r0),
            new Discard(0, r0, true, false),
            new Draw(1, d1),
            new Discard(1, d1, true, false),
            new Draw(2, N2),
            new Discard(2, N2, true, false),
            new Draw(0, d0),
            new Discard(0, d0, true, false));
    LocatedDecision selfDec = DecisionLocator.findNth(recordSelf, 0, 0, 2, null);
    int nHandIndex = selfDec.table().players().get(0).hand().indexOf("N");
    Assert.assertTrue(nHandIndex >= 0);
    ScenarioEdits edits =
        new ScenarioEdits(
            List.of(new RiverEdit(0, 0, "N", true)),
            null,
            List.of(new HandEdit(nHandIndex, replacementTile)),
            null,
            null,
            null,
            List.of(0, 1, 0));
    RewrittenRound rewritten = RoundRewriter.apply(recordSelf.rounds().get(0), selfDec, edits);
    Assert.assertEquals(rewritten.table().players().get(0).nuki(), 0);
    Assert.assertEquals(rewritten.table().players().get(1).nuki(), 1);
    Assert.assertEquals(rewritten.table().remaining(), selfDec.table().remaining());
    // 河 2 枚（席 0 と席 2）、ドラ 1 枚、B の北抜き 1 枚で物理 ID が重複なく 4 枚そろう。
    Set<Integer> northIds = new HashSet<>();
    Assert.assertEquals(Tiles.kind(rewritten.indicator()), Tiles.PEI);
    Assert.assertTrue(northIds.add(rewritten.indicator()));
    for (RecordEvent e : rewritten.events()) {
      if (e instanceof Discard d && Tiles.kind(d.tile()) == Tiles.PEI) {
        Assert.assertTrue(northIds.add(d.tile()), "duplicate north in discard: " + d.tile());
      } else if (e instanceof Nuki n) {
        Assert.assertTrue(northIds.add(n.tile()), "duplicate north in nuki: " + n.tile());
      }
    }
    Assert.assertEquals(northIds.size(), 4);
    Assert.assertNotNull(d3);
  }

  /** B05: 残り牌山 1 枚でも [2,0,0] -> [0,2,1]（ネット +1）は成功して残り 0 枚になる。 */
  @Test
  public void netDeltaUsesReleasedWallCapacity() {
    Pool pool = new Pool();
    int[][] deal = pool.dealWith(null, null, null);
    int ind = pool.next();
    pool.take(N0);
    pool.take(N1);
    List<RecordEvent> events = new ArrayList<>();
    for (int turn = 0; turn < 52; turn++) {
      int seat = turn % 3;
      if (turn == 3) {
        events.add(new Draw(0, N0));
        events.add(new Nuki(0, N0));
      } else if (turn == 6) {
        events.add(new Draw(0, N1));
        events.add(new Nuki(0, N1));
      }
      int id = pool.next();
      events.add(new Draw(seat, id));
      events.add(new Discard(seat, id, true, false));
    }
    LoadedRecord record = sanma(deal, ind, events.toArray(RecordEvent[]::new));
    LocatedDecision dec = DecisionLocator.findNth(record, 0, 0, 19, null);
    Assert.assertEquals(dec.table().remaining(), 1);
    RewrittenRound rewritten = RoundRewriter.apply(record.rounds().get(0), dec, nuki(0, 2, 1));
    Assert.assertEquals(rewritten.table().remaining(), 0);
    Assert.assertEquals(rewritten.table().players().get(0).nuki(), 0);
    Assert.assertEquals(rewritten.table().players().get(1).nuki(), 2);
    Assert.assertEquals(rewritten.table().players().get(2).nuki(), 1);
  }

  /** D02: nuki 配列内の null 要素は INVALID_EDIT、小数 1.5 は Gson で拒否される。 */
  @Test
  public void nullAndFractionalNukiValuesAreRejected() {
    Pool pool = new Pool();
    int[][] deal = pool.dealWith(null, null, null);
    int ind = pool.next();
    int d0 = pool.next();
    LoadedRecord opening = sanma(deal, ind, new Draw(0, d0), new Discard(0, d0, true, false));
    LocatedDecision dec = DecisionLocator.findNth(opening, 0, 0, 0, null);
    ScenarioEdits withNull =
        new ScenarioEdits(null, null, null, null, null, null, Arrays.asList(null, 0, 0));
    ReviewerException nullErr =
        Assert.expectThrows(
            ReviewerException.class,
            () -> RoundRewriter.apply(opening.rounds().get(0), dec, withNull));
    Assert.assertEquals(nullErr.code(), ErrorCode.INVALID_EDIT);

    Assert.expectThrows(
        JsonSyntaxException.class,
        () -> Json.GSON.fromJson("{\"nuki\":[0,0,1.5]}", ScenarioEdits.class));
  }

  /** D04②: B のツモが doraPending 中にしか無いときは +1 を拒む。 */
  @Test
  public void insertRejectedWhenSeatOnlyHasDoraPendingDraw() {
    Pool pool = new Pool();
    int d0 = pool.nextDistinctDiscard();
    int r = pool.nextDistinctDiscard();
    int[][] deal =
        pool.dealWith(
            new int[] {55},
            new int[] {52, 53, 54},
            new int[] {0, 1, 32, 36, 40, 48, 60, 68, 72, 80, 88, 96, 104});
    int ind = pool.next();
    int daiminkan =
        Meld.daiminkan(Tiles.P5, Meld.RelativeSource.KAMICHA, Meld.AkaSource.CONSUMED_HAND_TILE)
            .id();
    LoadedRecord record =
        sanma(
            deal,
            ind,
            new Draw(0, d0),
            new Discard(0, 55, false, false),
            new Call(1, daiminkan, List.of(52, 53, 54)),
            new Draw(1, r),
            new Discard(1, r, true, false));
    LocatedDecision dec = DecisionLocator.findNth(record, 0, 1, 1, null);
    Assert.assertEquals(dec.kind(), LocatedDecision.Kind.TURN);
    Assert.assertEquals(
        Assert.expectThrows(
                ReviewerException.class,
                () -> RoundRewriter.apply(record.rounds().get(0), dec, nuki(0, 1, 0)))
            .code(),
        ErrorCode.INVALID_EDIT);
  }

  /** D05②: 保留槓ドラ付きの北抜き後に判断前の順移先が無いときは削除を拒む。 */
  @Test
  public void removeRejectedWhenDeferredKanDoraHasNoShiftTargetBeforeDecision() {
    Pool pool = new Pool();
    int d0 = pool.nextDistinctDiscard();
    int r = pool.nextDistinctDiscard();
    int kanDora = pool.nextDistinctDiscard();
    int[][] deal =
        pool.dealWith(
            new int[] {55},
            new int[] {52, 53, 54},
            new int[] {0, 1, 32, 36, 40, 48, 60, 68, 72, 80, 88, 96, 104});
    int ind = pool.next();
    pool.take(N0);
    int daiminkan =
        Meld.daiminkan(Tiles.P5, Meld.RelativeSource.KAMICHA, Meld.AkaSource.CONSUMED_HAND_TILE)
            .id();
    LoadedRecord record =
        sanma(
            deal,
            ind,
            new Draw(0, d0),
            new Discard(0, 55, false, false),
            new Call(1, daiminkan, List.of(52, 53, 54)),
            new Draw(1, N0),
            new Nuki(1, N0),
            new DoraReveal(kanDora),
            new Draw(1, r),
            new Discard(1, r, true, false));
    LocatedDecision dec = DecisionLocator.findNth(record, 0, 1, 2, null);
    Assert.assertEquals(dec.table().players().get(1).nuki(), 1);
    Assert.assertEquals(
        Assert.expectThrows(
                ReviewerException.class,
                () -> RoundRewriter.apply(record.rounds().get(0), dec, nuki(0, 0, 0)))
            .code(),
        ErrorCode.INVALID_EDIT);
  }

  /** D06: 他家の立直時に残山が最小枚数（三麻は 3 枚）で、それ以前に +1 すると 2 枚になり違法となるため拒む。 */
  @Test
  public void insertBeforeOpponentRiichiWithFourLiveTilesLeftIsRejected() {
    Pool pool = new Pool();
    int riichiDiscard = 132;
    int[][] deal =
        pool.dealWith(
            tenpaiHand(),
            // 席 1 は中（132）単騎待ちの対々・国士形にして、turn 51 の席 0 立直宣言牌に応答させる。
            new int[] {0, 1, 32, 36, 68, 73, 106, 108, 112, 116, 120, 124, 128},
            null);
    int ind = pool.next();
    pool.take(riichiDiscard);
    List<RecordEvent> events = new ArrayList<>();
    for (int turn = 0; turn < 52; turn++) {
      int seat = turn % 3;
      if (turn == 51) {
        events.add(new Draw(seat, riichiDiscard));
        events.add(new Discard(seat, riichiDiscard, true, true));
        events.add(new RiichiAccepted(seat));
      } else {
        int id = pool.next();
        events.add(new Draw(seat, id));
        events.add(new Discard(seat, id, true, false));
      }
    }
    LoadedRecord record = sanma(deal, ind, events.toArray(RecordEvent[]::new));
    // turn 51 は席 0 立直（残山 3 = SANMA.riichiMinWall()）。直後の席 1 の応答局面（残山 3 >= 1）で
    // 席 1 に +1 すると、席 1 の全ツモが turn 51 より前のため席 0 立直時の残山が 3 -> 2 になり違法となる。
    LocatedDecision dec = DecisionLocator.findNth(record, 0, 1, 17, null);
    Assert.assertEquals(dec.kind(), LocatedDecision.Kind.RESPONSE);
    Assert.assertEquals(dec.table().remaining(), 3);
    ReviewerException err =
        Assert.expectThrows(
            ReviewerException.class,
            () -> RoundRewriter.apply(record.rounds().get(0), dec, nuki(0, 1, 0)));
    Assert.assertEquals(err.code(), ErrorCode.INVALID_EDIT);
  }

  /** E01: 罰分 0 のツモが 3 巡（1〜3 巡目以降）あるとき、+2 は別の巡目へ分散する。 */
  @Test
  public void addingTwoKitasSpreadsAcrossDistinctTurns() {
    Pool pool = new Pool();
    int[][] deal = pool.dealWith(null, null, null);
    int ind = pool.next();
    List<RecordEvent> events = new ArrayList<>();
    for (int turn = 0; turn < 12; turn++) {
      int seat = turn % 3;
      int id = pool.next();
      events.add(new Draw(seat, id));
      events.add(new Discard(seat, id, true, false));
    }
    LoadedRecord record = sanma(deal, ind, events.toArray(RecordEvent[]::new));
    LocatedDecision dec = DecisionLocator.findNth(record, 0, 0, 3, null);
    RewrittenRound rewritten = RoundRewriter.apply(record.rounds().get(0), dec, nuki(2, 0, 0));
    List<Integer> nukiIndices = new ArrayList<>();
    for (int i = 0; i < rewritten.events().size(); i++) {
      if (rewritten.events().get(i) instanceof Nuki n && n.seat() == 0) nukiIndices.add(i);
    }
    Assert.assertEquals(nukiIndices.size(), 2);
    // 同じツモに連続して挿入されていれば差は 2（Draw(N), Nuki(N), Draw(N), Nuki(N), Draw(X)）。
    Assert.assertTrue(
        nukiIndices.get(1) - nukiIndices.get(0) > 2,
        "Expected spread kitas, got positions " + nukiIndices);
    Assert.assertEquals(rewritten.table().remaining(), dec.table().remaining() - 2);
  }

  /** E02: 連続北抜き D(N0)->U(N0)->D(N1)->U(N1)->D(X) を 2->1、2->0 に減らしても合法に残る。 */
  @Test
  public void reducingConsecutiveKitasPreservesFinalDraw() {
    Pool pool = new Pool();
    int[][] deal = pool.dealWith(null, null, null);
    int ind = pool.next();
    int d0 = pool.next(), d1 = pool.next(), d2 = pool.next(), x = pool.next();
    pool.take(N0);
    pool.take(N1);
    LoadedRecord record =
        sanma(
            deal,
            ind,
            new Draw(0, d0),
            new Discard(0, d0, true, false),
            new Draw(1, d1),
            new Discard(1, d1, true, false),
            new Draw(2, d2),
            new Discard(2, d2, true, false),
            new Draw(0, N0),
            new Nuki(0, N0),
            new Draw(0, N1),
            new Nuki(0, N1),
            new Draw(0, x),
            new Discard(0, x, true, false));
    LocatedDecision dec = DecisionLocator.findNth(record, 0, 0, 3, null);
    String origDraw = dec.table().players().get(0).draw();
    RewrittenRound oneLeft = RoundRewriter.apply(record.rounds().get(0), dec, nuki(1, 0, 0));
    Assert.assertEquals(oneLeft.table().remaining(), dec.table().remaining() + 1);
    Assert.assertEquals(oneLeft.events().getLast(), new Draw(0, x));
    Assert.assertEquals(oneLeft.table().players().get(0).draw(), origDraw);
    SeatTable oneLeftTable = replay(record, 0, 3, nuki(1, 0, 0));
    Assert.assertEquals(oneLeftTable.view().nuki(0), 1);
    Assert.assertTrue(oneLeftTable.view().holds(x));
    Assert.assertEquals(oneLeftTable.view().last().kind(), TurnEvent.Kind.DRAW);
    Assert.assertEquals(oneLeftTable.view().last().tile(), Tiles.kind(x));
    Assert.assertTrue(oneLeftTable.view().last().rinshan());

    RewrittenRound zeroLeft = RoundRewriter.apply(record.rounds().get(0), dec, nuki(0, 0, 0));
    Assert.assertEquals(zeroLeft.table().remaining(), dec.table().remaining() + 2);
    Assert.assertEquals(zeroLeft.events().getLast(), new Draw(0, x));
    Assert.assertEquals(zeroLeft.table().players().get(0).draw(), origDraw);
    SeatTable zeroLeftTable = replay(record, 0, 3, nuki(0, 0, 0));
    Assert.assertEquals(zeroLeftTable.view().nuki(0), 0);
    Assert.assertTrue(zeroLeftTable.view().holds(x));
    Assert.assertEquals(zeroLeftTable.view().last().kind(), TurnEvent.Kind.DRAW);
    Assert.assertEquals(zeroLeftTable.view().last().tile(), Tiles.kind(x));
    Assert.assertFalse(zeroLeftTable.view().last().rinshan());
  }

  /** E03: 手持ち北（後巡）とツモ北即抜き（前巡）が同罰分のとき、ツモ北即抜きを優先して削除する。 */
  @Test
  public void removePrefersDrawnKitaOverLaterHeldNorth() {
    Pool pool = new Pool();
    int[][] deal = pool.dealWith(new int[] {N0}, null, null);
    int ind = pool.next();
    int d0 = pool.next(), d1 = pool.next(), d2 = pool.next();
    int r0 = pool.next(), d4 = pool.next(), d5 = pool.next();
    int x = pool.next(), r1 = pool.next(), d6 = pool.next(), d7 = pool.next(), d8 = pool.next();
    pool.take(N1);
    LoadedRecord record =
        sanma(
            deal,
            ind,
            new Draw(0, d0),
            new Discard(0, d0, true, false),
            new Draw(1, d1),
            new Discard(1, d1, true, false),
            new Draw(2, d2),
            new Discard(2, d2, true, false),
            new Draw(0, N1),
            new Nuki(0, N1),
            new Draw(0, r0),
            new Discard(0, r0, true, false),
            new Draw(1, d4),
            new Discard(1, d4, true, false),
            new Draw(2, d5),
            new Discard(2, d5, true, false),
            new Draw(0, x),
            new Nuki(0, N0),
            new Draw(0, r1),
            new Discard(0, r1, true, false),
            new Draw(1, d6),
            new Discard(1, d6, true, false),
            new Draw(2, d7),
            new Discard(2, d7, true, false),
            new Draw(0, d8),
            new Discard(0, d8, true, false));
    LocatedDecision dec = DecisionLocator.findNth(record, 0, 0, 5, null);
    RewrittenRound rewritten = RoundRewriter.apply(record.rounds().get(0), dec, nuki(1, 0, 0));
    Nuki kept =
        (Nuki) rewritten.events().stream().filter(e -> e instanceof Nuki).findFirst().orElseThrow();
    Assert.assertEquals(kept.tile(), N0, "Should remove drawn-and-kita'd N1, keeping held N0");
  }

  /** E05: 槓ドラ順移が必要な北抜き（後巡）と不要な北抜き（前巡）があるとき、順移不要側を優先削除する。 */
  @Test
  public void removePrefersNonShiftingKitaOverLaterKanDoraKita() {
    Pool pool = new Pool();
    int[][] deal =
        pool.dealWith(
            new int[] {55},
            new int[] {52, 53, 54},
            new int[] {0, 1, 32, 36, 40, 48, 60, 68, 72, 80, 88, 96, 104});
    int ind = pool.next();
    int d0 = pool.nextDistinctDiscard();
    int r0 = pool.nextDistinctDiscard();
    int d1 = pool.nextDistinctDiscard();
    int d2 = pool.nextDistinctDiscard();
    int r1 = pool.nextDistinctDiscard();
    int d3 = pool.nextDistinctDiscard();
    int kanDora = pool.nextDistinctDiscard();
    pool.take(N0);
    pool.take(N1);
    int daiminkan =
        Meld.daiminkan(Tiles.P5, Meld.RelativeSource.KAMICHA, Meld.AkaSource.CONSUMED_HAND_TILE)
            .id();
    LoadedRecord record =
        sanma(
            deal,
            ind,
            new Draw(0, d0),
            new Discard(0, d0, true, false),
            new Draw(1, N0),
            new Nuki(1, N0),
            new Draw(1, r0),
            new Discard(1, r0, true, false),
            new Draw(2, d1),
            new Discard(2, d1, true, false),
            new Draw(0, d2),
            new Discard(0, 55, false, false),
            new Call(1, daiminkan, List.of(52, 53, 54)),
            new Draw(1, N1),
            new Nuki(1, N1),
            new DoraReveal(kanDora),
            new Draw(1, r1),
            new Discard(1, r1, true, false),
            new Draw(2, d3),
            new Discard(2, d3, true, false));
    List<ScenarioWarning> w = warnings(record, 2, 1, nuki(0, 1, 0));
    Assert.assertFalse(hasWarning(w, Code.KAN_DORA_SHIFTED, null), w.toString());
  }

  /** E06: 2 回目が現在の槍北応答ウィンドウのとき、北 4 枚満杯でも 1 回目を削除して B に割り当てられる。 */
  @Test
  public void transferReusesEarlierKitaWhileProtectingActiveNukiResponse() {
    Pool pool = new Pool();
    int[][] deal =
        pool.dealWith(
            new int[] {N2},
            new int[] {0, 1, 32, 36, 68, 72, 104, 108, 112, 116, 124, 128, 132},
            null);
    int ind = pool.take(N3);
    int r0 = pool.next(), d1 = pool.next(), d2 = pool.next(), r1 = pool.next(), d3 = pool.next();
    pool.take(N0);
    pool.take(N1);
    LoadedRecord record =
        sanma(
            deal,
            ind,
            new Draw(0, N0),
            new Nuki(0, N0),
            new Draw(0, r0),
            new Discard(0, r0, true, false),
            new Draw(1, d1),
            new Discard(1, d1, true, false),
            new Draw(2, d2),
            new Discard(2, d2, true, false),
            new Draw(0, N1),
            new Nuki(0, N1),
            new Draw(0, r1),
            new Discard(0, r1, true, false),
            new Draw(1, d3),
            new Discard(1, d3, true, false));
    LocatedDecision respDec = DecisionLocator.findNth(record, 0, 1, 2, null);
    Assert.assertEquals(respDec.kind(), LocatedDecision.Kind.RESPONSE);
    RewrittenRound rewritten = RoundRewriter.apply(record.rounds().get(0), respDec, nuki(1, 1, 0));
    Assert.assertEquals(rewritten.table().players().get(0).nuki(), 1);
    Assert.assertEquals(rewritten.table().players().get(1).nuki(), 1);
    Assert.assertEquals(rewritten.table().remaining(), respDec.table().remaining());
    Assert.assertTrue(rewritten.events().getLast() instanceof Nuki);
    Nuki active = (Nuki) rewritten.events().getLast();
    Assert.assertEquals(active.seat(), 0);
    Assert.assertEquals(active.tile(), N1);
  }

  /** GPT #1A: 席 0 が貪欲に立直前へ入れると席 1 が詰まる局面でも、バックトラックして両方へ追加できる。 */
  @Test
  public void multiSeatInsertBacktracksWhenGreedyPreRiichiBlocksOtherSeat() {
    Pool pool = new Pool();
    int riichiDiscard = 132;
    int[][] deal = pool.dealWith(null, null, tenpaiHand());
    int ind = pool.next();
    pool.take(riichiDiscard);
    List<RecordEvent> events = new ArrayList<>();
    for (int turn = 0; turn < 52; turn++) {
      int seat = turn % 3;
      if (turn == 50) {
        events.add(new Draw(seat, riichiDiscard));
        events.add(new Discard(seat, riichiDiscard, true, true));
        events.add(new RiichiAccepted(seat));
      } else {
        int id = pool.next();
        events.add(new Draw(seat, id));
        events.add(new Discard(seat, id, true, false));
      }
    }
    LoadedRecord record = sanma(deal, ind, events.toArray(RecordEvent[]::new));
    // turn 51 は席 0 の 18 回目のツモ判断（index 17）。席 2 は残山 4 枚で立直済み。
    LocatedDecision dec = DecisionLocator.findNth(record, 0, 0, 17, null);
    Assert.assertEquals(dec.kind(), LocatedDecision.Kind.TURN);
    Assert.assertEquals(dec.table().remaining(), 3);
    ScenarioAnswer answer =
        ScenarioEngine.evaluate(record, dec, nuki(1, 1, 0), null, new RecordingPolicy(SANMA));
    RewrittenRound rewritten = RoundRewriter.apply(record.rounds().get(0), dec, nuki(1, 1, 0));
    Assert.assertEquals(rewritten.table().players().get(0).nuki(), 1);
    Assert.assertEquals(rewritten.table().players().get(1).nuki(), 1);
    Assert.assertEquals(rewritten.table().remaining(), 1);
    Assert.assertTrue(hasWarning(answer.warnings(), Code.RINSHAN_GAINED, null), answer.warnings().toString());
    SeatTable table = replay(record, 0, 17, nuki(1, 1, 0));
    Assert.assertEquals(table.view().nuki(0), 1);
    Assert.assertEquals(table.view().nuki(1), 1);
    Assert.assertEquals(table.view().liveLeft(), 1);
  }

  /** GPT #1B: 席 2 の後巡北抜き削除が単独で最善でも、席 0 への追加で詰まるときは前巡の北抜き削除へバックトラックする。 */
  @Test
  public void removeAndInsertBacktracksRemovalChoiceToFreePreRiichiWall() {
    Pool pool = new Pool();
    int riichiDiscard = 128;
    int r1 = 132;
    // 席 0 は中単騎の聴牌（河底のロン応答用）。暗槓 2 回分の 8 枚は席 2 の配牌に入れて衝突を避ける。
    int[][] deal =
        pool.dealWith(
            new int[] {48, 49, 50, 52, 53, 54, 56, 57, 58, 60, 61, 62, 134},
            tenpaiHand(),
            new int[] {0, 1, 2, 3, 32, 33, 34, 35});
    for (int id : new int[] {51, 55, 59, 63, 133, 135, N0, N1, riichiDiscard, r1}) {
      pool.take(id);
    }
    int ind = pool.next();
    int kanDora1 = pool.next();
    int kanDora2 = pool.next();
    List<RecordEvent> events = new ArrayList<>();
    for (int turn = 0; turn < 50; turn++) {
      int seat = turn % 3;
      if (turn == 2) {
        events.add(new Draw(seat, N0));
        events.add(new Nuki(seat, N0));
        int r0 = pool.next();
        events.add(new Draw(seat, r0));
        events.add(new Discard(seat, r0, true, false));
      } else if (turn == 5) {
        int k0 = pool.next();
        events.add(new Draw(seat, k0));
        events.add(new ClosedKan(seat, Tiles.M1));
        events.add(new DoraReveal(kanDora1));
        int r = pool.next();
        events.add(new Draw(seat, r));
        events.add(new Discard(seat, r, true, false));
      } else if (turn == 49) {
        events.add(new Draw(seat, riichiDiscard));
        events.add(new Discard(seat, riichiDiscard, true, true));
        events.add(new RiichiAccepted(seat));
      } else {
        int id = pool.next();
        events.add(new Draw(seat, id));
        events.add(new Discard(seat, id, true, false));
      }
    }
    // turn 49 終了時点で 52 枚消化、残山 3 枚。続く席 2 の暗槓で一発が消え、N1 後に残山 0 枚で打牌する。
    int k1 = pool.next();
    events.add(new Draw(2, k1));
    events.add(new ClosedKan(2, Tiles.M9));
    events.add(new DoraReveal(kanDora2));
    events.add(new Draw(2, N1));
    events.add(new Nuki(2, N1));
    events.add(new Draw(2, r1));
    events.add(new Discard(2, r1, true, false));
    LoadedRecord record = sanma(deal, ind, events.toArray(RecordEvent[]::new));
    // 席 0 の最後の判断（席 2 の r1 打牌への応答）を探す。
    LocatedDecision dec = DecisionLocator.findNth(record, 0, 0, 17, null);
    Assert.assertEquals(dec.kind(), LocatedDecision.Kind.RESPONSE);
    Assert.assertEquals(dec.table().remaining(), 0);
    Assert.assertEquals(dec.table().players().get(2).nuki(), 2);

    RewrittenRound rewritten = RoundRewriter.apply(record.rounds().get(0), dec, nuki(1, 0, 1));
    Assert.assertEquals(rewritten.table().players().get(0).nuki(), 1);
    Assert.assertEquals(rewritten.table().players().get(2).nuki(), 1);
    Assert.assertEquals(rewritten.table().remaining(), 0);
    SeatTable table = replay(record, 0, 17, nuki(1, 0, 1));
    Assert.assertEquals(table.view().nuki(0), 1);
    Assert.assertEquals(table.view().nuki(2), 1);
    Assert.assertEquals(table.view().liveLeft(), 0);
  }

  /** GPT #2: 槍北・槍槓の応答中に残山 1 枚しかないとき、他家への北抜き +1 は残山 0 枚になるため拒む。 */
  @Test
  public void insertRejectedAtKitaOrKakanResponseWhenOnlyOneLiveTileRemains() {
    // 1. 槍北応答（残山 1 枚）。席 0 は北待ちの国士無双形。
    {
      Pool pool = new Pool();
      int[] kokushiWaitN = {0, 32, 36, 68, 72, 104, 108, 112, 116, 124, 128, 132, 133};
      int[][] deal = pool.dealWith(kokushiWaitN, null, null);
      int ind = pool.next();
      pool.take(N0);
      List<RecordEvent> events = new ArrayList<>();
      for (int turn = 0; turn < 53; turn++) {
        int id = pool.next();
        events.add(new Draw(turn % 3, id));
        events.add(new Discard(turn % 3, id, true, false));
      }
      events.add(new Draw(2, N0));
      events.add(new Nuki(2, N0));
      int r = pool.next();
      events.add(new Draw(2, r));
      events.add(new Discard(2, r, true, false));
      LoadedRecord record = sanma(deal, ind, events.toArray(RecordEvent[]::new));
      LocatedDecision respDec = DecisionLocator.findNth(record, 0, 0, 18, null);
      Assert.assertEquals(respDec.kind(), LocatedDecision.Kind.RESPONSE);
      Assert.assertEquals(respDec.table().remaining(), 1);
      ReviewerException err =
          Assert.expectThrows(
              ReviewerException.class,
              () -> RoundRewriter.apply(record.rounds().get(0), respDec, nuki(1, 0, 0)));
      Assert.assertEquals(err.code(), ErrorCode.INVALID_EDIT);
    }

    // 2. 槍槓（加槓）応答（残山 1 枚）。席 0 は白待ちの国士無双形。
    {
      Pool pool = new Pool();
      int[] kokushiWaitHaku = {0, 32, 36, 68, 72, 104, 108, 112, 116, N0, 128, 132, 133};
      int[][] deal = pool.dealWith(kokushiWaitHaku, new int[] {125, 126, 129}, new int[] {124});
      pool.take(127);
      pool.take(134);
      pool.take(135);
      int ind = pool.next();
      int pon = Meld.pon(Tiles.HAKU, Meld.RelativeSource.SHIMOCHA, Meld.AkaSource.NONE).id();
      List<RecordEvent> events = new ArrayList<>();
      int draws = 0;
      int seat = 0;
      while (draws < 53) {
        int id = pool.next();
        events.add(new Draw(seat, id));
        draws++;
        if (draws == 3) {
          events.add(new Discard(2, 124, false, false));
          events.add(new Call(1, pon, List.of(125, 126)));
          events.add(new Discard(1, 129, false, false));
          seat = 2;
        } else {
          events.add(new Discard(seat, id, true, false));
          seat = (seat + 1) % 3;
        }
      }
      Assert.assertEquals(seat, 1);
      events.add(new Draw(1, 127));
      events.add(new AddedKan(1, Tiles.HAKU));
      int r = pool.next();
      events.add(new Draw(1, r));
      events.add(new Discard(1, r, true, false));
      LoadedRecord record = sanma(deal, ind, events.toArray(RecordEvent[]::new));
      LocatedDecision respDec = DecisionLocator.findNth(record, 0, 0, 19, null);
      Assert.assertEquals(respDec.kind(), LocatedDecision.Kind.RESPONSE);
      Assert.assertEquals(respDec.table().remaining(), 1);
      ReviewerException err =
          Assert.expectThrows(
              ReviewerException.class,
              () -> RoundRewriter.apply(record.rounds().get(0), respDec, nuki(1, 0, 0)));
      Assert.assertEquals(err.code(), ErrorCode.INVALID_EDIT);
    }
  }

  /** GPT #5: 立直宣言牌をポンした後の局面で警告を計算し、両立直の変化を正しく報告して一発等の誤警告を出さない。 */
  @Test
  public void callingRiichiDeclarationDiscardComputesPostCallWarnings() {
    int riichiDiscard = 132;
    int ponCode =
        Action.call(Meld.pon(Tiles.CHUN, Meld.RelativeSource.KAMICHA, Meld.AkaSource.NONE));

    // A: 親の第一巡北抜きを削ってポン -> 席 1 の立直が両立直に変わる。
    {
      Pool pool = new Pool();
      int[][] deal = pool.dealWith(null, tenpaiHand(), new int[] {133, 134});
      int ind = pool.next();
      int d0 = pool.nextDistinctDiscard();
      int d2 = pool.nextDistinctDiscard();
      pool.take(N0);
      pool.take(riichiDiscard);
      LoadedRecord record =
          sanma(
              deal,
              ind,
              new Draw(0, N0),
              new Nuki(0, N0),
              new Draw(0, d0),
              new Discard(0, d0, true, false),
              new Draw(1, riichiDiscard),
              new Discard(1, riichiDiscard, true, true),
              new RiichiAccepted(1),
              new Draw(2, d2),
              new Discard(2, d2, true, false));
      LocatedDecision dec = DecisionLocator.findNth(record, 0, 2, 0, null);
      Assert.assertEquals(dec.kind(), LocatedDecision.Kind.RESPONSE);
      ScenarioAnswer answer =
          ScenarioEngine.evaluate(record, dec, nuki(0, 0, 0), ponCode, new RecordingPolicy(SANMA));
      List<ScenarioWarning> w = answer.warnings();
      Assert.assertTrue(hasWarning(w, Code.DOUBLE_RIICHI_GAINED, 1), w.toString());
      Assert.assertTrue(
          w.stream()
              .noneMatch(
                  x ->
                      x.code() == Code.IPPATSU_LOST
                          || x.code() == Code.IPPATSU_GAINED
                          || x.code() == Code.FIRST_TURN_LOST
                          || x.code() == Code.FIRST_TURN_GAINED
                          || x.code() == Code.RINSHAN_GAINED
                          || x.code() == Code.RINSHAN_LOST),
          w.toString());
    }

    // B: 親の第一巡に北抜きを +1 してポン -> 席 1 の両立直が通常立直に変わる。
    {
      Pool pool = new Pool();
      int[][] deal = pool.dealWith(null, tenpaiHand(), new int[] {133, 134});
      int ind = pool.next();
      int d0 = pool.nextDistinctDiscard();
      int d2 = pool.nextDistinctDiscard();
      pool.take(riichiDiscard);
      LoadedRecord record =
          sanma(
              deal,
              ind,
              new Draw(0, d0),
              new Discard(0, d0, true, false),
              new Draw(1, riichiDiscard),
              new Discard(1, riichiDiscard, true, true),
              new RiichiAccepted(1),
              new Draw(2, d2),
              new Discard(2, d2, true, false));
      LocatedDecision dec = DecisionLocator.findNth(record, 0, 2, 0, null);
      Assert.assertEquals(dec.kind(), LocatedDecision.Kind.RESPONSE);
      ScenarioAnswer answer =
          ScenarioEngine.evaluate(record, dec, nuki(1, 0, 0), ponCode, new RecordingPolicy(SANMA));
      List<ScenarioWarning> w = answer.warnings();
      Assert.assertTrue(hasWarning(w, Code.DOUBLE_RIICHI_LOST, 1), w.toString());
      Assert.assertTrue(
          w.stream()
              .noneMatch(
                  x ->
                      x.code() == Code.IPPATSU_LOST
                          || x.code() == Code.IPPATSU_GAINED
                          || x.code() == Code.FIRST_TURN_LOST
                          || x.code() == Code.FIRST_TURN_GAINED
                          || x.code() == Code.RINSHAN_GAINED
                          || x.code() == Code.RINSHAN_LOST),
          w.toString());
    }
  }

  @Test
  public void opponentPonRequiresLiveTileAtCall() {
    for (int remaining : List.of(1, 2)) {
      Pool pool = new Pool();
      int[] wait = {0, 32, 36, 68, 72, 104, 108, 112, 116, N0, 124, 128, 129};
      int[] discarder = {48};
      int[] caller = {49, 50, 132};
      int[][] deal = remaining == 1
          ? pool.dealWith(wait, caller, discarder)
          : pool.dealWith(wait, discarder, caller);
      int indicator = pool.next();
      List<RecordEvent> events = new ArrayList<>();
      int draws = 55 - remaining;
      for (int i = 0; i < draws; i++) {
        int seat = i % 3;
        int tile = pool.next();
        events.add(new Draw(seat, tile));
        events.add(new Discard(seat, i == draws - 1 ? 48 : tile, i != draws - 1, false));
      }
      int callerSeat = remaining == 1 ? 1 : 2;
      int pon = Meld.pon(Tiles.P4, remaining == 1 ? Meld.RelativeSource.SHIMOCHA
          : Meld.RelativeSource.KAMICHA, Meld.AkaSource.NONE).id();
      events.add(new Call(callerSeat, pon, List.of(49, 50)));
      events.add(new Discard(callerSeat, 132, false, false));
      int nextSeat = (callerSeat + 1) % 3;
      int nextTile = pool.next();
      events.add(new Draw(nextSeat, nextTile));
      events.add(new Discard(nextSeat, nextTile, true, false));
      var start = new RoundStart(SANMA, 0, 0, 0, SCORES_3P);
      var round = new RecordedRound(start, deal, indicator, events,
          RoundResult.drawWithoutDetails(new int[] {-2000, 1000, 1000}));
      var meta = new RecordedGame.Meta("synthetic-3p", RecordedGame.Source.MJAI, List.of("A", "B", "C"));
      LoadedRecord record = TestRecords.unchecked(new RecordedGame(SANMA, List.of(round), SCORES_3P, meta));
      int ordinal = (draws + 2) / 3;
      if (remaining == 1) {
        ReviewerException error = Assert.expectThrows(
            ReviewerException.class, () -> replay(record, 0, ordinal, nuki(0, 1, 0)));
        Assert.assertEquals(error.code(), ErrorCode.INVALID_EDIT);
      } else {
        Assert.assertEquals(replay(record, 0, ordinal, nuki(0, 1, 0)).view().liveLeft(), 1);
      }
    }
  }

  @Test
  public void prefersKitaBeforeViewersDrawToPreserveRon() {
    Pool pool = new Pool();
    int[] pairs = {0, 1, 36, 37, 44, 45, 52, 53, 72, 73, 80, 81, N0};
    int[][] deal = pool.dealWith(new int[] {N1}, pairs, null);
    int indicator = pool.next();
    List<RecordEvent> events = new ArrayList<>();
    for (int seat = 0; seat < 3; seat++) {
      int tile = pool.nextDistinctDiscard();
      events.add(new Draw(seat, tile));
      events.add(new Discard(seat, tile, true, false));
    }
    events.add(new Draw(0, pool.next()));
    events.add(new Discard(0, N1, false, false));
    LoadedRecord record = sanma(deal, indicator, events.toArray(RecordEvent[]::new));
    SeatTable edited = replay(record, 1, 1, nuki(1, 0, 0));
    Assert.assertFalse(edited.view().furiten());
    Assert.assertEquals(edited.decisions().legal(0, 0), Action.code(Action.Type.RON_AGARI));
    Assert.assertFalse(hasWarning(warnings(record, 1, 1, nuki(1, 0, 0)), Code.FURITEN_GAINED, null));
  }

  @Test
  public void missedKitaRonChangesFuritenInBothDirections() {
    Pool pool = new Pool();
    int[] pairs = {0, 1, 36, 37, 44, 45, 52, 53, 72, 73, 80, 81, N0};
    int[][] deal = pool.dealWith(new int[] {N1}, pairs, null);
    int indicator = pool.next();
    int draw = pool.next();
    int next = pool.next();
    LoadedRecord record = sanma(deal, indicator,
        new Draw(0, draw), new Discard(0, N1, false, false),
        new Draw(1, next), new Discard(1, next, true, false));
    SeatTable original = replay(record, 1, 0, nuki(0, 0, 0));
    Assert.assertFalse(original.view().furiten());
    Assert.assertEquals(original.decisions().legal(0, 0), Action.code(Action.Type.RON_AGARI));
    SeatTable edited = replay(record, 1, 0, nuki(1, 0, 0));
    Assert.assertTrue(edited.view().furiten());
    Assert.assertEquals(edited.decisions().size(), 0);
    Assert.assertTrue(hasWarning(warnings(record, 1, 0, nuki(1, 0, 0)), Code.FURITEN_GAINED, null));

    Pool doubleWait = new Pool();
    int[] hand = {72, 76, 80, 84, 88, 92, 96, 97, 98, 100, 101, N0, N1};
    int[][] doubleDeal = doubleWait.dealWith(new int[] {102}, hand, null);
    doubleWait.take(N2);
    int dora = doubleWait.next();
    int replacement = doubleWait.next();
    int nextDraw = doubleWait.next();
    LoadedRecord withKita = sanma(doubleDeal, dora,
        new Draw(0, N2), new Nuki(0, N2), new Draw(0, replacement),
        new Discard(0, 102, false, false), new Draw(1, nextDraw),
        new Discard(1, nextDraw, true, false));
    List<ScenarioWarning> lost = warnings(withKita, 1, 1, nuki(0, 0, 0));
    Assert.assertTrue(hasWarning(lost, Code.FURITEN_LOST, null), lost.toString());
  }
}
