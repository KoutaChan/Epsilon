package com.epsilon.reviewer.engine;

import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.Boundary;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.engine.SeatTable;
import com.epsilon.mahjong.record.RecordEvent;
import com.epsilon.mahjong.record.RecordEvent.Discard;
import com.epsilon.mahjong.record.RecordEvent.Draw;
import com.epsilon.mahjong.record.RecordEvent.Nuki;
import com.epsilon.mahjong.record.RecordEvent.RiichiAccepted;
import com.epsilon.mahjong.record.RecordedGame;
import com.epsilon.mahjong.record.RecordedRound;
import com.epsilon.mahjong.record.ReplayDriver;
import com.epsilon.mahjong.record.RoundResult;
import com.epsilon.mahjong.rules.RoundStart;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.reviewer.engine.load.LoadedRecord;
import com.epsilon.reviewer.engine.load.TestRecords;
import com.epsilon.reviewer.engine.scenario.DecisionLocator;
import com.epsilon.reviewer.engine.scenario.DoraEdit;
import com.epsilon.reviewer.engine.scenario.HandEdit;
import com.epsilon.reviewer.engine.scenario.LocatedDecision;
import com.epsilon.reviewer.engine.scenario.RiverEdit;
import com.epsilon.reviewer.engine.scenario.RoundRewriter;
import com.epsilon.reviewer.engine.scenario.ScenarioAnswer;
import com.epsilon.reviewer.engine.scenario.ScenarioEdits;
import com.epsilon.reviewer.engine.scenario.ScenarioEngine;
import com.epsilon.reviewer.engine.scenario.ScenarioWarning;
import com.epsilon.reviewer.engine.scenario.ScenarioWarning.Code;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import org.testng.Assert;
import org.testng.annotations.Test;

/** Regression coverage for kita placement scoring and combined what-if edits. */
public class ScenarioNukiPlacementTest {
  private static final Variant SANMA = Variant.TENHOU_3P;
  private static final int[] SCORES_3P = {35000, 35000, 35000};
  private static final int N0 = Tiles.physicalId(Tiles.PEI, 0);
  private static final int N1 = Tiles.physicalId(Tiles.PEI, 1);
  private static final int N2 = Tiles.physicalId(Tiles.PEI, 2);
  private static final int N3 = Tiles.physicalId(Tiles.PEI, 3);

  private static final class Pool {
    private final Set<Integer> used = new HashSet<>();

    int take(int id) {
      Assert.assertTrue(SANMA.tiles().contains(id), "invalid tile id: " + id);
      Assert.assertTrue(used.add(id), "duplicate tile id: " + id);
      return id;
    }

    int nextExcluding(int... excludeKinds) {
      for (int id = 0; id < Tiles.PHYSICAL_IDS; id++) {
        if (!SANMA.tiles().contains(id)
            || Tiles.kind(id) == Tiles.PEI
            || used.contains(id)
            || containsKind(excludeKinds, Tiles.kind(id))) {
          continue;
        }
        used.add(id);
        return id;
      }
      throw new AssertionError("no tile left in pool");
    }

    int nextSafeHonorOrTerminal(int... excludeKinds) {
      int[] candidates = {
        Tiles.TON, Tiles.NAN, Tiles.SHA, Tiles.HAKU, Tiles.HATSU, Tiles.CHUN,
        Tiles.M1, Tiles.M9, Tiles.P1, Tiles.P9, Tiles.S1, Tiles.S9
      };
      for (int kind : candidates) {
        if (containsKind(excludeKinds, kind)) continue;
        for (int copy = 0; copy < 4; copy++) {
          int id = Tiles.physicalId(kind, copy);
          if (SANMA.tiles().contains(id) && !used.contains(id)) {
            used.add(id);
            return id;
          }
        }
      }
      return nextExcluding(excludeKinds);
    }

    private static boolean containsKind(int[] kinds, int target) {
      for (int kind : kinds) if (kind == target) return true;
      return false;
    }

    int[][] dealWith(int[]... presets) {
      Assert.assertEquals(presets.length, SANMA.seats());
      int[][] deal = new int[SANMA.seats()][];
      for (int[] preset : presets) {
        if (preset != null) {
          for (int id : preset) take(id);
        }
      }
      for (int s = 0; s < presets.length; s++) {
        int[] preset = presets[s];
        if (preset == null) {
          deal[s] = new int[13];
          for (int i = 0; i < 13; i++) deal[s][i] = nextExcluding(Tiles.P5, Tiles.P6, Tiles.M1);
        } else {
          deal[s] = Arrays.copyOf(preset, 13);
          for (int i = preset.length; i < 13; i++) {
            deal[s][i] = nextExcluding(Tiles.P5, Tiles.P6, Tiles.M1);
          }
        }
      }
      return deal;
    }
  }

  private static int t(int kind, int copy) {
    return Tiles.physicalId(kind, copy);
  }

  private static void turn(List<RecordEvent> events, int seat, int tile) {
    events.add(new Draw(seat, tile));
    events.add(new Discard(seat, tile, true, false));
  }

  private static LoadedRecord record(int[][] deal, int indicator, List<RecordEvent> events) {
    var start = new RoundStart(SANMA, 0, 0, 0, SCORES_3P);
    var round =
        new RecordedRound(
            start, deal, indicator, events, RoundResult.drawWithoutDetails(new int[3]));
    var meta =
        new RecordedGame.Meta(
            "scenario-nuki-placement", RecordedGame.Source.MJAI, List.of("A", "B", "C"));
    return TestRecords.unchecked(new RecordedGame(SANMA, List.of(round), SCORES_3P, meta));
  }

  private static ScenarioEdits edits(
      List<RiverEdit> rivers, List<HandEdit> hand, List<Integer> nuki) {
    return new ScenarioEdits(rivers, null, hand, null, null, null, nuki);
  }

  private static boolean hasWarning(List<ScenarioWarning> warnings, Code code, Integer seat) {
    return warnings.stream().anyMatch(w -> w.code() == code && Objects.equals(w.seat(), seat));
  }

  private static boolean hasAction(ScenarioAnswer answer, int code) {
    return Arrays.stream(answer.decision().actionIds()).anyMatch(id -> id == code);
  }

  private static LocatedDecision findLast(
      LoadedRecord rec, int seat, LocatedDecision.Kind kind) {
    RecordedRound round = rec.rounds().get(0);
    int totalEvents = round.events().size();
    var driver = new ReplayDriver(SANMA);
    var ws = new RuleWorkspace(SANMA);
    Boundary boundary = driver.start(round, ws);
    int seen = 0;
    int lastMatch = -1;
    while (boundary == Boundary.DECISIONS) {
      int slot = driver.engine().decisions().slotOf(seat);
      if (slot >= 0) {
        if (LocatedDecision.Kind.of(driver.engine().decisions().kind(slot)) == kind) {
          lastMatch = seen;
        }
        seen++;
      }
      if (driver.cursor() >= totalEvents) break;
      try {
        boundary = driver.step(ws);
      } catch (IllegalStateException ex) {
        if (ex.getMessage() != null && ex.getMessage().contains("The record ends before")) break;
        throw ex;
      }
    }
    Assert.assertTrue(lastMatch >= 0, "No " + kind + " decision for seat " + seat);
    return DecisionLocator.findNth(rec, 0, seat, lastMatch, null);
  }

  /** Haku triplet + 234p + 789s + 55p + 66p (yakuhai yaku on 5p/6p ron). */
  private static int[] yakuhaiShanponP5P6() {
    return new int[] {
      t(Tiles.HAKU, 0), t(Tiles.HAKU, 1), t(Tiles.HAKU, 2),
      t(Tiles.P2, 0), t(Tiles.P3, 0), t(Tiles.P4, 0),
      t(Tiles.S7, 0), t(Tiles.S8, 0), t(Tiles.S9, 0),
      t(Tiles.P5, 1), t(Tiles.P5, 2),
      t(Tiles.P6, 0), t(Tiles.P6, 1)
    };
  }

  /** Haku triplet + 234p + 123s + 11m + NN (yakuhai yaku on 1m/N ron). */
  private static int[] yakuhaiShanponM1North() {
    return new int[] {
      t(Tiles.HAKU, 0), t(Tiles.HAKU, 1), t(Tiles.HAKU, 2),
      t(Tiles.P2, 0), t(Tiles.P3, 0), t(Tiles.P4, 0),
      t(Tiles.S1, 0), t(Tiles.S2, 0), t(Tiles.S3, 0),
      t(Tiles.M1, 0), t(Tiles.M1, 1),
      N0, N1
    };
  }

  /** 444555666s + 77p + 発発 (tenpai on 7p/hatsu, can declare riichi discarding 9p). */
  private static int[] riichiTenpaiHand() {
    return new int[] {
      t(Tiles.S4, 0), t(Tiles.S5, 1), t(Tiles.S6, 0),
      t(Tiles.S4, 1), t(Tiles.S5, 2), t(Tiles.S6, 1),
      t(Tiles.S4, 2), t(Tiles.S5, 3), t(Tiles.S6, 2),
      t(Tiles.P7, 0), t(Tiles.P7, 1),
      t(Tiles.HATSU, 0), t(Tiles.HATSU, 1)
    };
  }

  /** South waits on 1m/9p; East's last extraction is after South's last draw. */
  private static LoadedRecord northWaitRecord(boolean earlyKita) {
    int[][] deal = {
      {36, 37, 38, 41, 42, 43, 45, 46, 47, 49, 50, 51, 52},
      {124, 125, 126, 40, 44, 48, 84, 89, 92, 0, 1, 68, 69},
      {72, 73, 74, 76, 77, 78, 80, 81, 82, 96, 97, 98, 99}
    };
    List<RecordEvent> events = new ArrayList<>();
    if (earlyKita) events.addAll(List.of(new Draw(0, N0), new Nuki(0, N0)));
    turn(events, 0, 116);
    turn(events, 1, 112);
    turn(events, 2, 108);
    turn(events, 0, 117);
    turn(events, 1, 113);
    turn(events, 2, 109);
    events.addAll(List.of(new Draw(0, N1), new Nuki(0, N1)));
    turn(events, 0, 2);
    return record(deal, 135, events);
  }

  @Test
  public void riverClearsFuritenAndKitaPreservesRon() {
    Pool pool = new Pool();
    int winM1 = pool.take(t(Tiles.M1, 2));
    int ind = pool.take(t(Tiles.P8, 0));
    pool.take(N2);
    int[][] deal = pool.dealWith(null, yakuhaiShanponM1North(), null);
    int d0 = pool.nextSafeHonorOrTerminal(Tiles.M1, Tiles.PEI, Tiles.HAKU, Tiles.P8);
    int d1 = pool.nextSafeHonorOrTerminal(Tiles.M1, Tiles.PEI, Tiles.HAKU, Tiles.P8);
    List<RecordEvent> events =
        List.of(
            new Draw(0, d0), new Discard(0, d0, true, false),
            new Draw(1, d1), new Discard(1, d1, true, false),
            new Draw(2, N2), new Discard(2, N2, true, false),
            new Draw(0, winM1), new Discard(0, winM1, true, false));

    LoadedRecord rec = record(deal, ind, events);
    LocatedDecision response = findLast(rec, 1, LocatedDecision.Kind.RESPONSE);

    ScenarioEdits combined =
        edits(List.of(new RiverEdit(2, 0, "9s", true)), null, List.of(1, 0, 0));
    ScenarioAnswer ans =
        ScenarioEngine.evaluate(rec, response, combined, null, new RecordingPolicy(SANMA));
    Assert.assertTrue(
        hasAction(ans, Action.code(Action.Type.RON_AGARI)),
        "Expected kita at turn 1 to preserve cleared furiten and ron 1m; warnings="
            + ans.warnings());
    Assert.assertEquals(ans.warnings(), List.of(ScenarioWarning.table(Code.FURITEN_LOST)));
  }

  @Test
  public void riverGainsFuritenWithKita() {
    Pool pool = new Pool();
    int p5Win = pool.take(t(Tiles.P5, 3));
    int ind = pool.take(t(Tiles.M9, 0));
    int[][] deal = pool.dealWith(null, yakuhaiShanponP5P6(), null);
    int d0 = pool.nextSafeHonorOrTerminal(Tiles.HAKU, Tiles.P5, Tiles.P6, Tiles.M9);
    int d1 = pool.nextSafeHonorOrTerminal(Tiles.HAKU, Tiles.P5, Tiles.P6, Tiles.M9);
    int d2 = pool.nextSafeHonorOrTerminal(Tiles.HAKU, Tiles.P5, Tiles.P6, Tiles.M9);
    List<RecordEvent> events =
        List.of(
            new Draw(0, d0), new Discard(0, d0, true, false),
            new Draw(1, d1), new Discard(1, d1, true, false),
            new Draw(2, d2), new Discard(2, d2, true, false),
            new Draw(0, p5Win), new Discard(0, p5Win, true, false));

    LoadedRecord rec = record(deal, ind, events);
    LocatedDecision response = findLast(rec, 1, LocatedDecision.Kind.RESPONSE);

    ScenarioEdits combined =
        edits(List.of(new RiverEdit(2, 0, "6p", true)), null, List.of(1, 0, 0));
    ScenarioAnswer ans =
        ScenarioEngine.evaluate(rec, response, combined, null, new RecordingPolicy(SANMA));
    Assert.assertFalse(hasAction(ans, Action.code(Action.Type.RON_AGARI)));
    Assert.assertEquals(
        ans.warnings(),
        List.of(new ScenarioWarning(Code.FURITEN_GAINED, null, ScenarioWarning.Furiten.TEMPORARY)));
  }

  @Test
  public void riverEditPlusKitaRemovalScoresAfterEdits() {
    Pool pool = new Pool();
    int winM1 = pool.take(t(Tiles.M1, 2));
    int riichiDiscard = pool.take(t(Tiles.P9, 0));
    int ind = pool.take(t(Tiles.P8, 0));
    pool.take(N2);
    pool.take(N3);
    int[][] deal = pool.dealWith(null, yakuhaiShanponM1North(), riichiTenpaiHand());
    int d0a =
        pool.nextSafeHonorOrTerminal(
            Tiles.M1, Tiles.PEI, Tiles.HAKU, Tiles.P8, Tiles.P9, Tiles.HATSU);
    int d1a =
        pool.nextSafeHonorOrTerminal(
            Tiles.M1, Tiles.PEI, Tiles.HAKU, Tiles.P8, Tiles.P9, Tiles.HATSU);
    List<RecordEvent> events =
        List.of(
            // Turn 1: seat 0 takes N2 (breaks seat 2's double riichi).
            new Draw(0, N2), new Nuki(0, N2), new Draw(0, d0a), new Discard(0, d0a, true, false),
            new Draw(1, d1a), new Discard(1, d1a, true, false),
            new Draw(2, riichiDiscard),
            new Discard(2, riichiDiscard, true, true),
            new RiichiAccepted(2),
            // Turn 2: seat 0 takes N3 (breaks seat 2's ippatsu & causes viewer missed-ron furiten).
            new Draw(0, N3), new Nuki(0, N3), new Draw(0, winM1), new Discard(0, winM1, true, false));

    LoadedRecord rec = record(deal, ind, events);
    LocatedDecision response = findLast(rec, 1, LocatedDecision.Kind.RESPONSE);

    // Without the river edit, keeping the second kita preserves missed-ron furiten.
    ScenarioAnswer removalOnly =
        ScenarioEngine.evaluate(
            rec, response, edits(null, null, List.of(1, 0, 0)), null, new RecordingPolicy(SANMA));
    Assert.assertEquals(
        removalOnly.warnings(), List.of(ScenarioWarning.seat(Code.DOUBLE_RIICHI_GAINED, 2)));

    // An unrelated change must not alter which extraction is kept.
    ScenarioAnswer unrelated =
        ScenarioEngine.evaluate(
            rec,
            response,
            edits(List.of(new RiverEdit(2, 0, "9m", true)), null, List.of(1, 0, 0)),
            null,
            new RecordingPolicy(SANMA));
    Assert.assertEquals(unrelated.warnings(), removalOnly.warnings());
    Assert.assertEquals(unrelated.decision().actionIds(), removalOnly.decision().actionIds());

    // Changing seat 2's riichi discard to 1m makes viewer furiten under both removals, so
    // removing the second kita (ippatsu gained) beats removing the first (double riichi gained).
    ScenarioAnswer combined =
        ScenarioEngine.evaluate(
            rec,
            response,
            edits(List.of(new RiverEdit(2, 0, "1m", true)), null, List.of(1, 0, 0)),
            null,
            new RecordingPolicy(SANMA));
    Assert.assertEquals(
        combined.warnings(), List.of(ScenarioWarning.seat(Code.IPPATSU_GAINED, 2)));
  }

  @Test
  public void freeingNorthForHandEditAndTransferPreservesRon() {
    // Subcase A: transfer one extraction from South (2 or 3 kitas) to East while changing 9p->N.
    for (int extracted : List.of(2, 3)) {
      int[][] deal = {
        {36, 37, 38, 41, 42, 43, 45, 46, 47, 49, 50, 51, 52},
        {124, 125, 126, 40, 44, 48, 84, 89, 92, 0, 1, 68, 69},
        {72, 73, 74, 76, 77, 78, 80, 81, 82, 96, 97, 98, 99}
      };
      List<RecordEvent> events = new ArrayList<>();
      turn(events, 0, 116);
      for (int i = 0; i < extracted; i++) {
        events.add(new Draw(1, N0 + i));
        events.add(new Nuki(1, N0 + i));
      }
      turn(events, 1, 70);
      turn(events, 2, 112);
      turn(events, 0, 2);
      LoadedRecord rec = record(deal, 135, events);
      LocatedDecision response = DecisionLocator.findNth(rec, 0, 1, extracted + 1, null);
      Assert.assertEquals(response.kind(), LocatedDecision.Kind.RESPONSE);
      var hand = response.table().players().get(1).hand();
      ScenarioEdits edit =
          edits(
              null,
              List.of(
                  new HandEdit(hand.indexOf("9p"), "N"),
                  new HandEdit(hand.lastIndexOf("9p"), "N")),
              List.of(1, 0, 0));
      var rewritten = RoundRewriter.apply(rec.rounds().get(0), response, edit);
      Assert.assertTrue(
          rewritten.events().get(1) instanceof Nuki,
          "expected East kita on turn 1 when south extracted " + extracted);
      ScenarioAnswer answer =
          ScenarioEngine.evaluate(rec, response, edit, null, new RecordingPolicy(SANMA));
      Assert.assertTrue(
          hasAction(answer, Action.code(Action.Type.RON_AGARI)),
          "south kita count " + extracted);
      Assert.assertEquals(answer.warnings(), List.of(ScenarioWarning.table(Code.FURITEN_LOST)));
    }

    // Subcase B: all 4 Norths visible initially; hand edit 9p->N requires freeing from seat 2.
    Pool pool = new Pool();
    int winM1 = pool.take(t(Tiles.M1, 2));
    int ind = pool.take(t(Tiles.P8, 0));
    pool.take(N1);
    pool.take(N2);
    pool.take(N3);
    int[] handOneNorth = {
      t(Tiles.HAKU, 0), t(Tiles.HAKU, 1), t(Tiles.HAKU, 2),
      t(Tiles.P2, 0), t(Tiles.P3, 0), t(Tiles.P4, 0),
      t(Tiles.S1, 0), t(Tiles.S2, 0), t(Tiles.S3, 0),
      t(Tiles.M1, 0), t(Tiles.M1, 1),
      N0, t(Tiles.P9, 0)
    };
    int[][] deal = pool.dealWith(null, handOneNorth, null);
    int d0a = pool.nextSafeHonorOrTerminal(Tiles.M1, Tiles.PEI, Tiles.HAKU, Tiles.P8, Tiles.P9);
    int d1a = pool.nextSafeHonorOrTerminal(Tiles.M1, Tiles.PEI, Tiles.HAKU, Tiles.P8, Tiles.P9);
    int d2a = pool.nextSafeHonorOrTerminal(Tiles.M1, Tiles.PEI, Tiles.HAKU, Tiles.P8, Tiles.P9);
    List<RecordEvent> events =
        List.of(
            new Draw(0, N1), new Nuki(0, N1), new Draw(0, d0a), new Discard(0, d0a, true, false),
            new Draw(1, d1a), new Discard(1, d1a, true, false),
            new Draw(2, N2), new Nuki(2, N2), new Draw(2, N3), new Nuki(2, N3),
            new Draw(2, d2a), new Discard(2, d2a, true, false),
            new Draw(0, winM1), new Discard(0, winM1, true, false));
    LoadedRecord rec = record(deal, ind, events);
    LocatedDecision response = findLast(rec, 1, LocatedDecision.Kind.RESPONSE);
    int p9Idx = response.table().players().get(1).hand().indexOf("9p");
    ScenarioEdits combined = edits(null, List.of(new HandEdit(p9Idx, "N")), List.of(2, 0, 0));
    ScenarioAnswer ans =
        ScenarioEngine.evaluate(rec, response, combined, null, new RecordingPolicy(SANMA));
    Assert.assertNotNull(ans.decision());
  }

  @Test
  public void removedLateKitaIsNotAReasonToPreserveFuriten() {
    for (boolean early : List.of(false, true)) {
      LoadedRecord rec = northWaitRecord(early);
      LocatedDecision dec = findLast(rec, 1, LocatedDecision.Kind.RESPONSE);
      var hand = dec.table().players().get(1).hand();
      var pair =
          List.of(
              new HandEdit(hand.indexOf("9p"), "N"), new HandEdit(hand.lastIndexOf("9p"), "N"));
      var counts = early ? List.of(1, 0, 0) : List.of(0, 0, 1);
      List<RecordEvent> first = null;
      for (var order : List.of(pair, pair.reversed())) {
        ScenarioEdits edit = edits(null, order, counts);
        ScenarioAnswer answer =
            ScenarioEngine.evaluate(rec, dec, edit, null, new RecordingPolicy(SANMA));
        Assert.assertTrue(hasAction(answer, Action.code(Action.Type.RON_AGARI)), "early=" + early);
        Assert.assertTrue(answer.warnings().isEmpty());
        var events = RoundRewriter.apply(rec.rounds().get(0), dec, edit).events();
        if (first != null) Assert.assertEquals(events, first);
        first = events;
      }
    }
  }

  @Test
  public void releasedNorthCanBecomeIndicatorOrDiscardButNotAFifthCopy() {
    LoadedRecord rec = northWaitRecord(true);
    LocatedDecision dec = findLast(rec, 1, LocatedDecision.Kind.RESPONSE);
    var hand = dec.table().players().get(1).hand();
    var pair =
        List.of(new HandEdit(hand.indexOf("9p"), "N"), new HandEdit(hand.lastIndexOf("9p"), "N"));
    for (boolean indicator : List.of(false, true)) {
      for (int count : List.of(1, 2)) {
        ScenarioEdits edit =
            new ScenarioEdits(
                indicator ? null : List.of(new RiverEdit(2, 0, "N", true)),
                indicator ? List.of(new DoraEdit(0, "N")) : null,
                pair,
                null,
                null,
                null,
                List.of(count, 0, 0));
        if (count == 2) {
          ReviewerException ex =
              Assert.expectThrows(
                  ReviewerException.class,
                  () -> RoundRewriter.apply(rec.rounds().get(0), dec, edit));
          Assert.assertEquals(ex.code(), ErrorCode.INVALID_EDIT);
        } else {
          var round = RoundRewriter.apply(rec.rounds().get(0), dec, edit);
          Assert.assertEquals(round.table().players().get(0).nuki(), 1);
          Assert.assertEquals(
              indicator
                  ? round.table().dora().get(0)
                  : round.table().players().get(2).river().get(0).tile(),
              "N");
          Assert.assertTrue(
              hasAction(
                  ScenarioEngine.evaluate(rec, dec, edit, null, new RecordingPolicy(SANMA)),
                  Action.code(Action.Type.RON_AGARI)));
        }
      }
    }
  }

  @Test
  public void transferKeepsTheSameSideOfRiichi() {
    for (boolean before : List.of(true, false)) {
      Pool pool = new Pool();
      pool.take(N0);
      int[][] deal = pool.dealWith(null, null, yakuhaiShanponP5P6());
      int ind = pool.nextExcluding(Tiles.P5, Tiles.P6);
      List<RecordEvent> events = new ArrayList<>();
      var kita = List.of(new Draw(0, N0), new Nuki(0, N0));
      if (before) events.addAll(kita);
      turn(events, 0, pool.nextExcluding(Tiles.P5, Tiles.P6));
      turn(events, 1, pool.nextExcluding(Tiles.P5, Tiles.P6));
      int declaration = pool.nextExcluding(Tiles.P5, Tiles.P6);
      events.add(new Draw(2, declaration));
      events.add(new Discard(2, declaration, true, true));
      events.add(new RiichiAccepted(2));
      if (!before) events.addAll(kita);
      turn(events, 0, pool.nextExcluding(Tiles.P5, Tiles.P6));
      turn(events, 1, pool.nextExcluding(Tiles.P5, Tiles.P6));
      turn(events, 2, pool.nextExcluding(Tiles.P5, Tiles.P6));
      LoadedRecord rec = record(deal, ind, events);
      LocatedDecision dec = findLast(rec, 2, LocatedDecision.Kind.TURN);
      ScenarioEdits edit = edits(null, null, List.of(0, 1, 0));
      var rewritten = RoundRewriter.apply(rec.rounds().get(0), dec, edit).events();
      Assert.assertEquals(rewritten.get(3) instanceof Nuki, before);
      ScenarioAnswer answer =
          ScenarioEngine.evaluate(rec, dec, edit, null, new RecordingPolicy(SANMA));
      Assert.assertTrue(answer.warnings().isEmpty(), answer.warnings().toString());
    }
  }

  @Test
  public void existingRiverFuritenPlusKitaProducesNoFuritenWarning() {
    Pool pool = new Pool();
    int winM1 = pool.take(t(Tiles.M1, 2));
    int ownM1 = pool.take(t(Tiles.M1, 3));
    int ind = pool.take(t(Tiles.P8, 0));
    int[][] deal = pool.dealWith(null, yakuhaiShanponM1North(), null);
    int d0 = pool.nextSafeHonorOrTerminal(Tiles.M1, Tiles.PEI, Tiles.HAKU, Tiles.P8);
    int d2 = pool.nextSafeHonorOrTerminal(Tiles.M1, Tiles.PEI, Tiles.HAKU, Tiles.P8);
    List<RecordEvent> events =
        List.of(
            new Draw(0, d0), new Discard(0, d0, true, false),
            new Draw(1, ownM1), new Discard(1, ownM1, true, false),
            new Draw(2, d2), new Discard(2, d2, true, false),
            new Draw(0, winM1), new Discard(0, winM1, true, false));
    LoadedRecord rec = record(deal, ind, events);
    LocatedDecision response = findLast(rec, 1, LocatedDecision.Kind.RESPONSE);

    ScenarioAnswer ans =
        ScenarioEngine.evaluate(
            rec, response, edits(null, null, List.of(0, 0, 1)), null, new RecordingPolicy(SANMA));
    Assert.assertFalse(hasWarning(ans.warnings(), Code.FURITEN_GAINED, null), ans.warnings().toString());
    Assert.assertFalse(hasWarning(ans.warnings(), Code.FURITEN_LOST, null), ans.warnings().toString());
  }

  @Test
  public void precedingKitaMustLeaveThreeLiveTilesAtRiichi() {
    for (int draws : new int[] {51, 52}) {
      Pool pool = new Pool();
      int[] hand = yakuhaiShanponM1North();
      int ind = pool.take(t(Tiles.P8, 0));
      int riichiTile = pool.take(t(Tiles.M1, 2));
      int actor = (draws - 1) % 3;
      int[][] deal =
          actor == 0
              ? pool.dealWith(riichiTenpaiHand(), hand, null)
              : pool.dealWith(null, hand, riichiTenpaiHand());
      List<RecordEvent> events = new ArrayList<>();
      for (int i = 0; i < draws; i++) {
        int s = i % 3;
        if (i == draws - 1) {
          events.add(new Draw(s, riichiTile));
          events.add(new Discard(s, riichiTile, true, true));
          events.add(new RiichiAccepted(s));
        } else {
          int id = pool.nextExcluding(Tiles.PEI, Tiles.M1, Tiles.P9, Tiles.HAKU, Tiles.P7, Tiles.HATSU);
          events.add(new Draw(s, id));
          events.add(new Discard(s, id, true, false));
        }
      }
      LoadedRecord rec = record(deal, ind, events);
      LocatedDecision dec = findLast(rec, 1, LocatedDecision.Kind.RESPONSE);
      Assert.assertEquals(dec.table().remaining(), 55 - draws);
      ScenarioEdits addKita = edits(null, null, List.of(1, 0, 0));
      if (draws == 51) {
        var rewritten = RoundRewriter.apply(rec.rounds().get(0), dec, addKita);
        Assert.assertEquals(rewritten.table().remaining(), 3);
      } else {
        ReviewerException error =
            Assert.expectThrows(
                ReviewerException.class,
                () -> RoundRewriter.apply(rec.rounds().get(0), dec, addKita));
        Assert.assertEquals(error.code(), ErrorCode.INVALID_EDIT);
      }
    }
  }

  @Test
  public void infeasibleInsertCandidateDoesNotPoisonSharedFuritenTarget() {
    // Seat 0 has two kitas: N2 before seat 2's riichi (leaving 3 live tiles, exact minimum)
    // and N3 after seat 2's riichi (causing viewer missed-ron furiten).
    // Removing 1 kita from seat 0 and adding 1 kita to seat 1 (whose only draws are before
    // riichi):
    // - Removing N3 passes removal+edit replay but fails insertOutcomes (riichi wall 3 -> 2).
    // - Removing N2 frees pre-riichi live wall (3 -> 4) and succeeds.
    Pool pool = new Pool();
    int winM1 = pool.take(t(Tiles.M1, 2));
    int riichiDiscard = pool.take(t(Tiles.P9, 0));
    int ind = pool.take(t(Tiles.P8, 0));
    pool.take(N2);
    pool.take(N3);
    int[][] deal = pool.dealWith(null, yakuhaiShanponM1North(), riichiTenpaiHand());
    List<RecordEvent> events = new ArrayList<>();
    // Draw 0 (seat 0): extract N2 before riichi.
    events.add(new Draw(0, N2));
    events.add(new Nuki(0, N2));
    // Fill draws up to 50 total (turn 49 is seat 1, turn 50 is seat 2 riichi declaration).
    // Live wall: 55 - 1(N2) - 50(draws) = 4 before riichi; after draw 50 (seat 2 riichi) = 3.
    int drawsBeforeRiichi = 50;
    for (int i = 0; i < drawsBeforeRiichi; i++) {
      int seat = i % 3;
      int id = pool.nextExcluding(Tiles.M1, Tiles.PEI, Tiles.HAKU, Tiles.P7, Tiles.HATSU);
      turn(events, seat, id);
    }
    // Seat 2 (index 50 % 3 == 2) declares riichi with liveLeft == 3.
    events.add(new Draw(2, riichiDiscard));
    events.add(new Discard(2, riichiDiscard, true, true));
    events.add(new RiichiAccepted(2));
    // After riichi: seat 0 extracts N3 (causes missed-ron furiten for viewer seat 1) and deals 1m.
    events.add(new Draw(0, N3));
    events.add(new Nuki(0, N3));
    events.add(new Draw(0, winM1));
    events.add(new Discard(0, winM1, true, false));

    LoadedRecord rec = record(deal, ind, events);
    LocatedDecision response = findLast(rec, 1, LocatedDecision.Kind.RESPONSE);
    Assert.assertEquals(response.kind(), LocatedDecision.Kind.RESPONSE);
    Assert.assertEquals(response.table().players().get(0).nuki(), 2);

    // Transfer 1 kita from seat 0 to seat 1.
    ScenarioEdits transfer = edits(null, null, List.of(1, 1, 0));
    var rewritten = RoundRewriter.apply(rec.rounds().get(0), response, transfer);
    Assert.assertEquals(rewritten.table().players().get(0).nuki(), 1);
    Assert.assertEquals(rewritten.table().players().get(1).nuki(), 1);
    // Confirm the feasible removal (early N2) was selected and N3 remained after riichi.
    int riichiPos = -1;
    int lastNukiPos = -1;
    for (int i = 0; i < rewritten.events().size(); i++) {
      if (rewritten.events().get(i) instanceof RiichiAccepted) riichiPos = i;
      if (rewritten.events().get(i) instanceof Nuki n && n.seat() == 0) lastNukiPos = i;
    }
    Assert.assertTrue(lastNukiPos > riichiPos, "expected seat 0's remaining kita after riichi");
    ScenarioAnswer answer =
        ScenarioEngine.evaluate(rec, response, transfer, null, new RecordingPolicy(SANMA));
    Assert.assertFalse(hasAction(answer, Action.code(Action.Type.RON_AGARI)));
    Assert.assertFalse(hasWarning(answer.warnings(), Code.FURITEN_LOST, null));
  }

  @Test
  public void furitenPreservationOutranksDoubleRiichiAndIppatsuOnInsertion() {
    Pool pool = new Pool();
    int riichiDiscard = pool.take(t(Tiles.P9, 0));
    int ind = pool.take(t(Tiles.P8, 0));
    int[] pairs = {0, 1, 36, 37, 44, 45, 52, 53, 72, 73, 80, 81, N0};
    int[] winNorth = {N1};
    int[][] deal = pool.dealWith(winNorth, pairs, riichiTenpaiHand());
    int d0 = pool.nextSafeHonorOrTerminal(Tiles.M1, Tiles.P1, Tiles.P3, Tiles.P5, Tiles.S1, Tiles.S3, Tiles.PEI, Tiles.P7, Tiles.P8, Tiles.P9, Tiles.HATSU);
    int d1 = pool.nextSafeHonorOrTerminal(Tiles.M1, Tiles.P1, Tiles.P3, Tiles.P5, Tiles.S1, Tiles.S3, Tiles.PEI, Tiles.P7, Tiles.P8, Tiles.P9, Tiles.HATSU);
    int d0b = pool.nextSafeHonorOrTerminal(Tiles.M1, Tiles.P1, Tiles.P3, Tiles.P5, Tiles.S1, Tiles.S3, Tiles.PEI, Tiles.P7, Tiles.P8, Tiles.P9, Tiles.HATSU);
    List<RecordEvent> events =
        List.of(
            // Turn 1: seat 0 draws d0 (before seat 2's double riichi and before seat 1's draw).
            new Draw(0, d0), new Discard(0, d0, true, false),
            new Draw(1, d1), new Discard(1, d1, true, false),
            // Seat 2 declares double riichi.
            new Draw(2, riichiDiscard),
            new Discard(2, riichiDiscard, true, true),
            new RiichiAccepted(2),
            // Turn 2: seat 0 draws d0b and discards N1 (seat 1 can ron N1 if no late kita).
            // Inserting seat 0's kita here breaks seat 2's ippatsu AND causes furiten for seat 1.
            // Inserting on turn 1 breaks double riichi + ippatsu (wait: seat 1's discard doesn't
            // clear double riichi) -> wait: seat 0 turn 1 breaks double riichi, preserves RON.
            new Draw(0, d0b), new Discard(0, N1, false, false));
    LoadedRecord rec = record(deal, ind, events);
    LocatedDecision response = findLast(rec, 1, LocatedDecision.Kind.RESPONSE);

    ScenarioAnswer ans =
        ScenarioEngine.evaluate(
            rec, response, edits(null, null, List.of(1, 0, 0)), null, new RecordingPolicy(SANMA));
    Assert.assertTrue(
        hasAction(ans, Action.code(Action.Type.RON_AGARI)),
        "expected turn-1 insertion preserving ron over double riichi; warnings="
            + ans.warnings());
    Assert.assertTrue(
        hasWarning(ans.warnings(), Code.DOUBLE_RIICHI_LOST, 2), ans.warnings().toString());
    Assert.assertFalse(
        hasWarning(ans.warnings(), Code.FURITEN_GAINED, null), ans.warnings().toString());
  }
}
