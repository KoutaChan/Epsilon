package com.epsilon.reviewer.engine;

import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.action.Meld;
import com.epsilon.mahjong.engine.Boundary;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.record.RecordEvent;
import com.epsilon.mahjong.record.RecordEvent.Call;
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
import com.epsilon.reviewer.engine.scenario.HandEdit;
import com.epsilon.reviewer.engine.scenario.LocatedDecision;
import com.epsilon.reviewer.engine.scenario.RiverEdit;
import com.epsilon.reviewer.engine.scenario.ScenarioAnswer;
import com.epsilon.reviewer.engine.scenario.ScenarioEdits;
import com.epsilon.reviewer.engine.scenario.ScenarioEngine;
import com.epsilon.reviewer.engine.scenario.ScenarioWarning;
import com.epsilon.reviewer.engine.scenario.ScenarioWarning.Code;
import com.epsilon.reviewer.engine.scenario.ScenarioWarning.Furiten;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.json.Json;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import org.testng.Assert;
import org.testng.annotations.Test;

/** Regression coverage for furiten change reporting, subtype classification, and kita edit errors. */
public class ScenarioFuritenTest {
  private static final Variant SANMA = Variant.TENHOU_3P;
  private static final Variant YONMA = Variant.TENHOU_4P;
  private static final int[] SCORES_3P = {35000, 35000, 35000};
  private static final int[] SCORES_4P = {25000, 25000, 25000, 25000};
  private static final int N0 = Tiles.physicalId(Tiles.PEI, 0);
  private static final int N1 = Tiles.physicalId(Tiles.PEI, 1);
  private static final int N2 = Tiles.physicalId(Tiles.PEI, 2);

  private static final class Pool {
    private final Variant variant;
    private final Set<Integer> used = new HashSet<>();

    Pool(Variant variant) {
      this.variant = variant;
    }

    int take(int id) {
      Assert.assertTrue(variant.tiles().contains(id), "invalid tile id for " + variant + ": " + id);
      Assert.assertTrue(used.add(id), "duplicate tile id: " + id);
      return id;
    }

    int nextExcluding(int... excludeKinds) {
      for (int id = 0; id < Tiles.PHYSICAL_IDS; id++) {
        if (!variant.tiles().contains(id)
            || Tiles.kind(id) == Tiles.PEI
            || used.contains(id)
            || containsKind(excludeKinds, Tiles.kind(id))) {
          continue;
        }
        used.add(id);
        return id;
      }
      throw new AssertionError("no tile left in pool for " + variant);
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
          if (variant.tiles().contains(id) && !used.contains(id)) {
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
      Assert.assertEquals(presets.length, variant.seats());
      int[][] deal = new int[variant.seats()][];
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

  private static LoadedRecord record(
      Variant variant, int[] scores, int[][] deal, int indicator, List<RecordEvent> events) {
    var start = new RoundStart(variant, 0, 0, 0, scores);
    var round =
        new RecordedRound(
            start,
            deal,
            indicator,
            events,
            RoundResult.drawWithoutDetails(new int[variant.seats()]));
    List<String> names =
        variant.seats() == 3 ? List.of("A", "B", "C") : List.of("A", "B", "C", "D");
    var meta = new RecordedGame.Meta("scenario-furiten", RecordedGame.Source.MJAI, names);
    return TestRecords.unchecked(new RecordedGame(variant, List.of(round), scores, meta));
  }

  private static ScenarioEdits edits(
      List<RiverEdit> rivers, List<HandEdit> hand, List<Integer> nuki) {
    return new ScenarioEdits(rivers, null, hand, null, null, null, nuki);
  }

  private static boolean hasAction(ScenarioAnswer answer, int code) {
    return Arrays.stream(answer.decision().actionIds()).anyMatch(id -> id == code);
  }

  private static LocatedDecision findLast(
      LoadedRecord rec, int seat, LocatedDecision.Kind kind, int expectedRemaining) {
    Variant variant = rec.game().variant();
    RecordedRound round = rec.rounds().get(0);
    int totalEvents = round.events().size();
    var driver = new ReplayDriver(variant);
    var ws = new RuleWorkspace(variant);
    Boundary boundary = driver.start(round, ws);
    int seen = 0;
    int lastMatch = -1;
    while (boundary == Boundary.DECISIONS) {
      int slot = driver.engine().decisions().slotOf(seat);
      if (slot >= 0) {
        if (LocatedDecision.Kind.of(driver.engine().decisions().kind(slot)) == kind
            && (expectedRemaining < 0
                || driver.engine().view(seat).liveLeft() == expectedRemaining)) {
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

  /** Seat 1 waits on 1m/N with West having already discarded N2 (temporary furiten). */
  private static LoadedRecord temporaryFuritenNorthRound() {
    Pool pool = new Pool(SANMA);
    int ind = pool.take(t(Tiles.P8, 0));
    int d0 = pool.take(t(Tiles.S8, 0));
    int d1 = pool.take(t(Tiles.S9, 0));
    pool.take(N2);
    int win = pool.take(t(Tiles.M1, 2));
    int[][] deal = pool.dealWith(null, yakuhaiShanponM1North(), null);
    return record(
        SANMA,
        SCORES_3P,
        deal,
        ind,
        List.of(
            new Draw(0, d0), new Discard(0, d0, true, false),
            new Draw(1, d1), new Discard(1, d1, true, false),
            new Draw(2, N2), new Discard(2, N2, true, false),
            new Draw(0, win), new Discard(0, win, true, false)));
  }

  @Test
  public void riverEditAloneReportsFuritenChangesInSanmaAndYonma() {
    for (Variant variant : List.of(SANMA, YONMA)) {
      int[] scores = variant.seats() == 3 ? SCORES_3P : SCORES_4P;
      int lastOpp = variant.seats() - 1;
      int p5Win = t(Tiles.P5, 3);
      int p6River = t(Tiles.P6, 2);

      // (a) Opponent river edit: safe -> 6p causes temporary furiten.
      {
        Pool pool = new Pool(variant);
        pool.take(p5Win);
        pool.take(p6River);
        int ind = pool.take(t(Tiles.M9, 0));
        int[] discards = {t(Tiles.P1, 0), t(Tiles.P9, 0), t(Tiles.S1, 0), t(Tiles.TON, 0)};
        for (int s = 0; s < variant.seats(); s++) pool.take(discards[s]);
        int[][] deal =
            variant.seats() == 3
                ? pool.dealWith(null, yakuhaiShanponP5P6(), null)
                : pool.dealWith(null, yakuhaiShanponP5P6(), null, null);
        List<RecordEvent> events = new ArrayList<>();
        for (int s = 0; s < variant.seats(); s++) turn(events, s, discards[s]);
        turn(events, 0, p5Win);

        LoadedRecord rec = record(variant, scores, deal, ind, events);
        LocatedDecision response = findLast(rec, 1, LocatedDecision.Kind.RESPONSE, -1);
        ScenarioAnswer ans =
            ScenarioEngine.evaluate(
                rec,
                response,
                edits(List.of(new RiverEdit(lastOpp, 0, "6p", true)), null, null),
                null,
                new RecordingPolicy(variant));
        Assert.assertFalse(hasAction(ans, Action.code(Action.Type.RON_AGARI)), variant.toString());
        Assert.assertEquals(
            ans.warnings(),
            List.of(new ScenarioWarning(Code.FURITEN_GAINED, null, Furiten.TEMPORARY)),
            variant.toString());
      }

      // (b) Self river edit: safe -> 6p causes discard furiten.
      {
        Pool pool = new Pool(variant);
        pool.take(p5Win);
        pool.take(p6River);
        int ind = pool.take(t(Tiles.M9, 0));
        int[] discards = {t(Tiles.P1, 0), t(Tiles.P9, 0), t(Tiles.S1, 0), t(Tiles.TON, 0)};
        for (int s = 0; s < variant.seats(); s++) pool.take(discards[s]);
        int[][] deal =
            variant.seats() == 3
                ? pool.dealWith(null, yakuhaiShanponP5P6(), null)
                : pool.dealWith(null, yakuhaiShanponP5P6(), null, null);
        List<RecordEvent> events = new ArrayList<>();
        for (int s = 0; s < variant.seats(); s++) turn(events, s, discards[s]);
        turn(events, 0, p5Win);

        LoadedRecord rec = record(variant, scores, deal, ind, events);
        LocatedDecision response = findLast(rec, 1, LocatedDecision.Kind.RESPONSE, -1);
        ScenarioAnswer ans =
            ScenarioEngine.evaluate(
                rec,
                response,
                edits(List.of(new RiverEdit(1, 0, "6p", true)), null, null),
                null,
                new RecordingPolicy(variant));
        Assert.assertFalse(hasAction(ans, Action.code(Action.Type.RON_AGARI)), variant.toString());
        Assert.assertEquals(
            ans.warnings(),
            List.of(new ScenarioWarning(Code.FURITEN_GAINED, null, Furiten.DISCARD)),
            variant.toString());
      }

      // (c) Self river edit: 6p -> 9p clears discard furiten and restores RON.
      {
        Pool pool = new Pool(variant);
        pool.take(p5Win);
        pool.take(p6River);
        int ind = pool.take(t(Tiles.M9, 0));
        int[] discards = {t(Tiles.P1, 0), p6River, t(Tiles.S1, 0), t(Tiles.TON, 0)};
        for (int s = 0; s < variant.seats(); s++) {
          if (s != 1) pool.take(discards[s]);
        }
        int[][] deal =
            variant.seats() == 3
                ? pool.dealWith(null, yakuhaiShanponP5P6(), null)
                : pool.dealWith(null, yakuhaiShanponP5P6(), null, null);
        List<RecordEvent> events = new ArrayList<>();
        for (int s = 0; s < variant.seats(); s++) turn(events, s, discards[s]);
        turn(events, 0, p5Win);

        LoadedRecord rec = record(variant, scores, deal, ind, events);
        LocatedDecision response = findLast(rec, 1, LocatedDecision.Kind.RESPONSE, -1);
        ScenarioAnswer ans =
            ScenarioEngine.evaluate(
                rec,
                response,
                edits(List.of(new RiverEdit(1, 0, "9p", true)), null, null),
                null,
                new RecordingPolicy(variant));
        Assert.assertTrue(hasAction(ans, Action.code(Action.Type.RON_AGARI)), variant.toString());
        Assert.assertEquals(
            ans.warnings(), List.of(ScenarioWarning.table(Code.FURITEN_LOST)), variant.toString());
      }
    }
  }

  @Test
  public void handEditAloneReportsDiscardFuriten() {
    Pool pool = new Pool(SANMA);
    int p5Win = pool.take(t(Tiles.P5, 3));
    int p6River = pool.take(t(Tiles.P6, 2));
    int ind = pool.take(t(Tiles.M9, 0));
    int[] oneShanten = {
      t(Tiles.HAKU, 0), t(Tiles.HAKU, 1), t(Tiles.HAKU, 2),
      t(Tiles.P2, 0), t(Tiles.P3, 0), t(Tiles.P4, 0),
      t(Tiles.S7, 0), t(Tiles.S8, 0), t(Tiles.S9, 0),
      t(Tiles.P5, 1), t(Tiles.P5, 2),
      t(Tiles.P6, 0), t(Tiles.P9, 0)
    };
    int[][] deal = pool.dealWith(null, oneShanten, null);
    int d0 = pool.nextSafeHonorOrTerminal(Tiles.HAKU, Tiles.P5, Tiles.P6, Tiles.P9, Tiles.M9);
    int d2 = pool.nextSafeHonorOrTerminal(Tiles.HAKU, Tiles.P5, Tiles.P6, Tiles.P9, Tiles.M9);
    LoadedRecord rec =
        record(
            SANMA,
            SCORES_3P,
            deal,
            ind,
            List.of(
                new Draw(0, d0), new Discard(0, d0, true, false),
                new Draw(1, p6River), new Discard(1, p6River, true, false),
                new Draw(2, d2), new Discard(2, d2, true, false),
                new Draw(0, p5Win), new Discard(0, p5Win, true, false)));

    LocatedDecision response = findLast(rec, 1, LocatedDecision.Kind.RESPONSE, -1);
    int p9Idx = response.table().players().get(1).hand().indexOf("9p");
    ScenarioAnswer ans =
        ScenarioEngine.evaluate(
            rec,
            response,
            edits(null, List.of(new HandEdit(p9Idx, "6p")), null),
            null,
            new RecordingPolicy(SANMA));
    Assert.assertFalse(hasAction(ans, Action.code(Action.Type.RON_AGARI)));
    Assert.assertTrue(
        hasAction(ans, Action.code(Action.Type.PON, Tiles.P5, Action.TileSelection.NON_AKA)));
    Assert.assertEquals(
        ans.warnings(),
        List.of(new ScenarioWarning(Code.FURITEN_GAINED, null, Furiten.DISCARD)));

    // Safe own-river edit produces no warning.
    ScenarioAnswer safe =
        ScenarioEngine.evaluate(
            rec,
            response,
            edits(List.of(new RiverEdit(1, 0, "9m", true)), null, null),
            null,
            new RecordingPolicy(SANMA));
    Assert.assertTrue(safe.warnings().isEmpty(), safe.warnings().toString());
  }

  @Test
  public void discardFuritenTakesPriorityOverTemporaryAndSerializes() {
    LoadedRecord rec = temporaryFuritenNorthRound();
    LocatedDecision response = findLast(rec, 1, LocatedDecision.Kind.RESPONSE, -1);
    ScenarioAnswer ans =
        ScenarioEngine.evaluate(
            rec,
            response,
            edits(List.of(new RiverEdit(1, 0, "N", true)), null, null),
            null,
            new RecordingPolicy(SANMA));
    Assert.assertEquals(
        ans.warnings(),
        List.of(new ScenarioWarning(Code.FURITEN_GAINED, null, Furiten.DISCARD)));
    var json = Json.GSON.toJsonTree(ans).getAsJsonObject();
    var warning = json.getAsJsonArray("warnings").get(0).getAsJsonObject();
    Assert.assertEquals(warning.get("code").getAsString(), "furiten_gained");
    Assert.assertEquals(warning.get("furiten").getAsString(), "DISCARD");
    Assert.assertFalse(warning.has("seat"));
  }

  @Test
  public void unrelatedRiverEditKeepsTemporaryFuritenSilent() {
    LoadedRecord rec = temporaryFuritenNorthRound();
    LocatedDecision response = findLast(rec, 1, LocatedDecision.Kind.RESPONSE, -1);
    ScenarioAnswer ans =
        ScenarioEngine.evaluate(
            rec,
            response,
            edits(List.of(new RiverEdit(1, 0, "9p", true)), null, null),
            null,
            new RecordingPolicy(SANMA));
    Assert.assertTrue(ans.warnings().isEmpty(), ans.warnings().toString());
  }

  @Test
  public void afterCallOnWinningTilePreservesPreCallFuritenSemantics() {
    int pon5p = Action.code(Action.Type.PON, Tiles.P5, Action.TileSelection.NON_AKA);

    // Waiting on 5p/6p (unrelated to North).
    {
      Pool pool = new Pool(SANMA);
      int p5Win = pool.take(t(Tiles.P5, 3));
      int ind = pool.take(t(Tiles.M9, 0));
      int[][] deal = pool.dealWith(null, yakuhaiShanponP5P6(), null);
      int d0 = pool.nextSafeHonorOrTerminal(Tiles.HAKU, Tiles.P5, Tiles.P6, Tiles.M9);
      int d1 = pool.nextSafeHonorOrTerminal(Tiles.HAKU, Tiles.P5, Tiles.P6, Tiles.M9);
      int d2 = pool.nextSafeHonorOrTerminal(Tiles.HAKU, Tiles.P5, Tiles.P6, Tiles.M9);
      LoadedRecord rec =
          record(
              SANMA,
              SCORES_3P,
              deal,
              ind,
              List.of(
                  new Draw(0, d0), new Discard(0, d0, true, false),
                  new Draw(1, d1), new Discard(1, d1, true, false),
                  new Draw(2, d2), new Discard(2, d2, true, false),
                  new Draw(0, p5Win), new Discard(0, p5Win, true, false)));
      LocatedDecision response = findLast(rec, 1, LocatedDecision.Kind.RESPONSE, -1);

      // Unrelated kita + PON -> no warning.
      ScenarioAnswer unrelatedKita =
          ScenarioEngine.evaluate(
              rec, response, edits(null, null, List.of(0, 0, 1)), pon5p, new RecordingPolicy(SANMA));
      Assert.assertTrue(unrelatedKita.warnings().isEmpty(), unrelatedKita.warnings().toString());

      // Empty edits + PON -> no warning.
      ScenarioAnswer empty =
          ScenarioEngine.evaluate(
              rec, response, edits(null, null, null), pon5p, new RecordingPolicy(SANMA));
      Assert.assertTrue(empty.warnings().isEmpty(), empty.warnings().toString());

      // River edit causing furiten + PON -> reports TEMPORARY furiten.
      ScenarioAnswer riverFuriten =
          ScenarioEngine.evaluate(
              rec,
              response,
              edits(List.of(new RiverEdit(2, 0, "6p", true)), null, null),
              pon5p,
              new RecordingPolicy(SANMA));
      Assert.assertEquals(
          riverFuriten.warnings(),
          List.of(new ScenarioWarning(Code.FURITEN_GAINED, null, Furiten.TEMPORARY)));
    }

    // Genuine edit-induced furiten from kita (waiting on 5p/N) + PON(5p).
    {
      Pool pool = new Pool(SANMA);
      int p5Win = pool.take(t(Tiles.P5, 3));
      int ind = pool.take(t(Tiles.M9, 0));
      int[] waitP5N = {
        t(Tiles.HAKU, 0), t(Tiles.HAKU, 1), t(Tiles.HAKU, 2),
        t(Tiles.P2, 0), t(Tiles.P3, 0), t(Tiles.P4, 0),
        t(Tiles.S7, 0), t(Tiles.S8, 0), t(Tiles.S9, 0),
        t(Tiles.P5, 1), t(Tiles.P5, 2),
        N0, N1
      };
      int[][] deal = pool.dealWith(null, waitP5N, null);
      int d0 = pool.nextSafeHonorOrTerminal(Tiles.HAKU, Tiles.P5, Tiles.PEI, Tiles.M9);
      int d1 = pool.nextSafeHonorOrTerminal(Tiles.HAKU, Tiles.P5, Tiles.PEI, Tiles.M9);
      int d2 = pool.nextSafeHonorOrTerminal(Tiles.HAKU, Tiles.P5, Tiles.PEI, Tiles.M9);
      LoadedRecord rec =
          record(
              SANMA,
              SCORES_3P,
              deal,
              ind,
              List.of(
                  new Draw(0, d0), new Discard(0, d0, true, false),
                  new Draw(1, d1), new Discard(1, d1, true, false),
                  new Draw(2, d2), new Discard(2, d2, true, false),
                  new Draw(0, p5Win), new Discard(0, p5Win, true, false)));
      LocatedDecision response = findLast(rec, 1, LocatedDecision.Kind.RESPONSE, -1);

      ScenarioAnswer kitaFuriten =
          ScenarioEngine.evaluate(
              rec, response, edits(null, null, List.of(0, 0, 1)), pon5p, new RecordingPolicy(SANMA));
      Assert.assertEquals(
          kitaFuriten.warnings(),
          List.of(new ScenarioWarning(Code.FURITEN_GAINED, null, Furiten.TEMPORARY)));
    }

    // Combined hand+kita edit clearing furiten + PON(1m) must still report FURITEN_LOST.
    {
      int[][] deal = {
        {36, 37, 38, 41, 42, 43, 45, 46, 47, 49, 50, 51, 52},
        {124, 125, 126, 40, 44, 48, 84, 89, 92, 0, 1, 68, 69},
        {72, 73, 74, 76, 77, 78, 80, 81, 82, 96, 97, 98, 99}
      };
      List<RecordEvent> events = new ArrayList<>();
      turn(events, 0, 116);
      events.add(new Draw(1, N0));
      events.add(new Nuki(1, N0));
      events.add(new Draw(1, N1));
      events.add(new Nuki(1, N1));
      turn(events, 1, 70);
      turn(events, 2, 112);
      turn(events, 0, 2);
      LoadedRecord rec = record(SANMA, SCORES_3P, deal, 135, events);
      LocatedDecision response = DecisionLocator.findNth(rec, 0, 1, 3, null);
      var hand = response.table().players().get(1).hand();
      ScenarioEdits combined =
          edits(
              null,
              List.of(
                  new HandEdit(hand.indexOf("9p"), "N"),
                  new HandEdit(hand.lastIndexOf("9p"), "N")),
              List.of(1, 0, 0));
      int pon1m = Action.code(Action.Type.PON, Tiles.M1, Action.TileSelection.NON_AKA);
      ScenarioAnswer answer =
          ScenarioEngine.evaluate(rec, response, combined, pon1m, new RecordingPolicy(SANMA));
      Assert.assertNotNull(answer.table());
      Assert.assertEquals(answer.warnings(), List.of(ScenarioWarning.table(Code.FURITEN_LOST)));
    }
  }

  @Test
  public void riichiDrawUsesLockedWaitsForDiscardAndRiichiFuriten() {
    checkDrawFuriten(
        true,
        false,
        List.of(new ScenarioWarning(Code.FURITEN_GAINED, null, Furiten.DISCARD)),
        new RiverEdit(1, 0, "6p", true));
    checkDrawFuriten(
        true,
        true,
        List.of(ScenarioWarning.table(Code.FURITEN_LOST)),
        new RiverEdit(1, 0, "9p", true));
    checkDrawFuriten(
        true,
        false,
        List.of(new ScenarioWarning(Code.FURITEN_GAINED, null, Furiten.RIICHI)),
        new RiverEdit(2, 1, "6p", true));
    checkDrawFuriten(false, false, List.of(), new RiverEdit(1, 0, "6p", true));
  }

  private static void checkDrawFuriten(
      boolean locked, boolean initiallyFuriten, List<ScenarioWarning> expected, RiverEdit edit) {
    Pool pool = new Pool(SANMA);
    int riichiDiscard = pool.take(t(Tiles.P9, 0));
    int p6ForRiver = pool.take(t(Tiles.P6, 2));
    int drawTurn3 = pool.take(t(Tiles.P9, 1));
    int turn3SelfDraw = pool.take(t(Tiles.P9, 2));
    int safe = pool.take(t(Tiles.P9, 3));
    int ind = pool.take(t(Tiles.M9, 0));
    int[][] deal = pool.dealWith(null, yakuhaiShanponP5P6(), null);
    int d0a = pool.nextSafeHonorOrTerminal(Tiles.HAKU, Tiles.P5, Tiles.P6, Tiles.P9, Tiles.M9);
    int d1a = initiallyFuriten ? p6ForRiver : safe;
    int d2a = pool.nextSafeHonorOrTerminal(Tiles.HAKU, Tiles.P5, Tiles.P6, Tiles.P9, Tiles.M9);
    int d0b = pool.nextSafeHonorOrTerminal(Tiles.HAKU, Tiles.P5, Tiles.P6, Tiles.P9, Tiles.M9);
    int d2b = pool.nextSafeHonorOrTerminal(Tiles.HAKU, Tiles.P5, Tiles.P6, Tiles.P9, Tiles.M9);
    List<RecordEvent> events =
        new ArrayList<>(
            List.of(
                new Draw(0, d0a), new Discard(0, d0a, true, false),
                new Draw(1, d1a), new Discard(1, d1a, true, false),
                new Draw(2, d2a), new Discard(2, d2a, true, false),
                new Draw(0, d0b), new Discard(0, d0b, true, false),
                new Draw(1, riichiDiscard),
                new Discard(1, riichiDiscard, true, locked),
                new RiichiAccepted(1),
                new Draw(2, d2b), new Discard(2, d2b, true, false),
                new Draw(0, drawTurn3), new Discard(0, drawTurn3, true, false),
                new Draw(1, turn3SelfDraw), new Discard(1, turn3SelfDraw, true, false)));
    if (!locked) events.removeIf(RiichiAccepted.class::isInstance);

    LoadedRecord rec = record(SANMA, SCORES_3P, deal, ind, events);
    LocatedDecision turn = findLast(rec, 1, LocatedDecision.Kind.TURN, -1);
    Assert.assertEquals(turn.riichi(), locked);
    ScenarioAnswer answer =
        ScenarioEngine.evaluate(
            rec, turn, edits(List.of(edit), null, null), null, new RecordingPolicy(SANMA));
    Assert.assertEquals(answer.warnings(), expected);
  }

  @Test
  public void kitaInsertErrorMessageReflectsWallAndCallConstraints() {
    Pool pool = new Pool(SANMA);
    int p8a = t(Tiles.P8, 0), p8b = t(Tiles.P8, 1), p8c = t(Tiles.P8, 2);
    int ind = pool.take(t(Tiles.M9, 0));
    int[][] deal = pool.dealWith(new int[] {p8b, p8c}, null, new int[] {p8a});
    List<RecordEvent> events = new ArrayList<>();
    int draws = 54;
    for (int i = 0; i < draws; i++) {
      int s = i % 3;
      int tile = pool.nextExcluding(Tiles.P8);
      events.add(new Draw(s, tile));
      boolean trigger = i == draws - 1;
      events.add(new Discard(s, trigger ? p8a : tile, !trigger, false));
    }
    int ponMeld = Meld.pon(Tiles.P8, Meld.RelativeSource.KAMICHA, Meld.AkaSource.NONE).id();
    events.add(new Call(0, ponMeld, List.of(p8b, p8c)));
    events.add(new Discard(0, deal[0][12], false, false));

    LoadedRecord rec = record(SANMA, SCORES_3P, deal, ind, events);
    LocatedDecision postCall = findLast(rec, 0, LocatedDecision.Kind.TURN, 1);

    ReviewerException ex =
        Assert.expectThrows(
            ReviewerException.class,
            () ->
                ScenarioEngine.evaluate(
                    rec,
                    postCall,
                    edits(null, null, List.of(0, 1, 0)),
                    null,
                    new RecordingPolicy(SANMA)));
    Assert.assertEquals(ex.code(), ErrorCode.INVALID_EDIT);
    Assert.assertFalse(ex.getMessage().contains("no legal draw"), ex.getMessage());
    Assert.assertTrue(ex.getMessage().contains("calls"), ex.getMessage());
    Assert.assertTrue(ex.getMessage().contains("riichi"), ex.getMessage());
    Assert.assertTrue(ex.getMessage().contains("replacement draws"), ex.getMessage());
  }
}
