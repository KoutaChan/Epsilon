package com.epsilon.prism.input;

import static com.epsilon.mahjong.rules.Variant.TENHOU_3P;
import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationSchema.EventKind;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.engine.EngineDecisionKind;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.prism.TableWalk;
import com.epsilon.prism.input.InputBlob.ActionColumn;
import com.epsilon.prism.input.InputSchema.DiscardExact;
import com.epsilon.prism.input.InputSchema.TileField;
import com.epsilon.prism.input.InputSchema.TransitionField;
import com.epsilon.prism.input.InputSchema.TransitionScalar;
import java.util.Arrays;
import java.util.EnumSet;
import org.testng.annotations.Factory;
import org.testng.annotations.Test;

/** V4 の牌の列にある、通った牌と打牌後の手の値を照合する。 */
public class TileFactsTest {

  private final Variant variant;
  private final int seats;
  private final long greedySeed;
  private final long callsSeed;

  @Factory(dataProvider = "variants", dataProviderClass = InputFormatTest.class)
  public TileFactsTest(Variant variant) {
    this.variant = variant;
    seats = variant.seats();
    greedySeed = variant == TENHOU_3P ? 510 : 500;
    callsSeed = variant == TENHOU_3P ? 8210 : 8200;
  }

  /** 直前の九筒は、二筒をツモ切りして立直したときだけ、同じ手に通った牌として残る。 */
  @Test
  public void onlyTsumogiriRiichiKeepsTilesPassedBeforeTheDeclaration() {
    var row = new RowEncoder(InputFormat.of(variant, InputGeneration.V4));
    for (boolean tsumogiri : new boolean[] {true, false}) {
      var scene = PlayedScene.first(variant).hand(1, "123p456p789s11s44z").draws("9p2p").start();
      scene.play("0:DAHAI_TSUMOGIRI(9p)");
      scene.stepTo(1, EngineDecisionKind.TURN);
      scene.play(tsumogiri ? "1:RIICHI_TSUMOGIRI(2p)" : "1:RIICHI_DAHAI(2p)");
      scene.stepTo(2, EngineDecisionKind.TURN);
      row.at(scene, 2);
      int token = row.tokenizer.token(Tiles.P9);
      assertEquals(row.tile(token, TileField.PASSED_SINCE_CHANGE, seats - 2), tsumogiri ? 1 : 0);
    }
  }

  /** 相手の手が変わってから通った牌の印を、イベントを前から読んだ結果と総当たりで照合する。 */
  @Test
  public void tilesPassedSinceAHandChangedMatchTheEvents() {
    Readings check = new Readings();
    int games = 4;
    new TableWalk(variant, TableWalk.Policy.GREEDY).run(greedySeed + 20_000, games, check);
    new TableWalk(variant, TableWalk.Policy.CALLS).run(callsSeed + 20_000, games, check);
    assertTrue(check.passed > 0, "passed tiles " + check.passed);
    assertTrue(check.beyondCycle > 0, "tiles passed before the last discard " + check.beyondCycle);
    assertTrue(check.afterMeld > 0, "hands last changed by a meld " + check.afterMeld);
    assertTrue(check.unchanged > 0, "hands not changed yet " + check.unchanged);
    if (variant == TENHOU_3P) {
      assertTrue(check.afterNuki > 0, "hands last changed by a taken-out north " + check.afterNuki);
    }
  }

  /** 手が変わった後に通った牌の列を、イベントを前から読んで作った値と照合する。 */
  private final class Readings implements TableWalk.Visitor {
    private final RowEncoder encoder = new RowEncoder(InputFormat.of(variant, InputGeneration.V4));
    private final Observation.EventRecord record = new Observation.EventRecord();
    private final long[] sinceDiscard = new long[seats];
    private final long[] sinceChange = new long[seats];
    private final EventKind[] lastChange = new EventKind[seats];
    private long decisions;
    private long passed;
    private long beyondCycle;
    private long afterMeld;
    private long afterNuki;
    private long unchanged;

    @Override
    public void decision(Engine engine, int slot) {
      Observation read = encoder.encode(engine, slot);
      history(read);
      for (int seat = 1; seat < seats; seat++) {
        passed += Long.bitCount(sinceChange[seat]);
        beyondCycle += Long.bitCount(sinceChange[seat] & ~sinceDiscard[seat]);
        if (lastChange[seat] == null) unchanged++;
        if (lastChange[seat] == EventKind.MELD) afterMeld++;
        if (lastChange[seat] == EventKind.NUKI) afterNuki++;
        for (int kind = 0; kind < Tiles.KINDS; kind++) {
          if (variant.tiles().copies(kind) == 0) continue;
          assertEquals(
              encoder.tile(encoder.tokenizer.token(kind), TileField.PASSED_SINCE_CHANGE, seat - 1),
              Tiles.contains(sinceChange[seat], kind) ? 1 : 0,
              "kind "
                  + kind
                  + " passed since the hand of seat "
                  + seat
                  + " changed, decision "
                  + decisions);
        }
      }
      decisions++;
    }

    /** イベントを前から読み、席ごとに、最後の打牌の後と最後に手が変わった後にほかの席が捨てた牌を作る。 */
    private void history(Observation read) {
      Arrays.fill(sinceDiscard, 0L);
      Arrays.fill(sinceChange, 0L);
      Arrays.fill(lastChange, null);
      for (int e = 0; e < read.events(); e++) {
        read.readEvent(e, record);
        int author = record.author();
        if (record.kind() != EventKind.DISCARD) {
          sinceChange[author] = 0L;
          lastChange[author] = record.kind();
          continue;
        }
        long bit = Tiles.bit(record.discardTile());
        for (int seat = 0; seat < seats; seat++) {
          if (seat == author) continue;
          sinceDiscard[seat] |= bit;
          sinceChange[seat] |= bit;
        }
        sinceDiscard[author] = 0L;
        if (!record.discardTsumogiri()) {
          sinceChange[author] = 0L;
          lastChange[author] = EventKind.DISCARD;
        }
      }
    }
  }

  /** 牌に書いた打った後の手の事実を、同じ行の、その牌を立直せずに打つ遷移の列と照合する。 */
  @Test
  public void discardFactsMatchTheDiscardTransitions() {
    DiscardFacts check = new DiscardFacts();
    int games = 4;
    new TableWalk(variant, TableWalk.Policy.CALLS).run(callsSeed + 40_000, games, check);
    new TableWalk(variant, TableWalk.Policy.GREEDY).run(greedySeed + 40_000, games, check);
    assertTrue(check.discards > 0, "discards " + check.discards);
    assertTrue(check.tenpai > 0, "tenpai discards " + check.tenpai);
    assertTrue(check.yakuWaits > 0, "discards with yaku waits " + check.yakuWaits);
    assertTrue(check.furiten > 0, "furiten discards " + check.furiten);
    assertTrue(check.riichi > 0, "riichi discards " + check.riichi);
    assertTrue(check.redAndPlain > 0, "kinds discarded as red and as plain " + check.redAndPlain);
    assertTrue(check.withoutDiscards > 0, "decisions without discards " + check.withoutDiscards);
  }

  /** 牌のトークンの打った後の手の事実を、同じ行の遷移のフィールド・数値・厳密な値と比べる。 */
  private final class DiscardFacts implements TableWalk.Visitor {
    private final RowEncoder encoder = new RowEncoder(InputFormat.of(variant, InputGeneration.V4));
    private final EnumSet<TileField> fields =
        EnumSet.range(TileField.DISCARD_SHANTEN, TileField.DISCARD_LIVE_TSUMO_YAKU_WAITS);
    private final int[] dama = new int[Tiles.KINDS];
    private long decisions;
    private long discards;
    private long tenpai;
    private long yakuWaits;
    private long furiten;
    private long riichi;
    private long redAndPlain;
    private long withoutDiscards;

    @Override
    public void decision(Engine engine, int slot) {
      Observation read = encoder.encode(engine, slot);
      Arrays.fill(dama, -1);
      long declarable = 0L;
      long red = 0L;
      long plain = 0L;
      for (int action = 0; action < read.legalActions(); action++) {
        Action chosen = read.action(action);
        if (chosen.type() == Action.Type.RIICHI_DAHAI) {
          declarable |= Tiles.bit(chosen.tile());
        }
        if (chosen.type() != Action.Type.DAHAI) {
          continue;
        }
        if (chosen.selection().red()) {
          red |= Tiles.bit(chosen.tile());
        } else {
          plain |= Tiles.bit(chosen.tile());
        }
        if (dama[chosen.tile()] < 0 || !chosen.selection().red()) {
          dama[chosen.tile()] = action;
        }
      }
      redAndPlain += Long.bitCount(red & plain);
      long written = 0L;
      for (int kind = 0; kind < Tiles.KINDS; kind++) {
        if (dama[kind] < 0) {
          continue;
        }
        int token = encoder.tokenizer.token(kind);
        written |= 1L << token;
        discard(read, token, dama[kind], (declarable & Tiles.bit(kind)) != 0L);
      }
      assertEquals(declarable & ~kinds(dama), 0L, "riichi discards without a dama discard");
      for (int token = 0; token < encoder.format.tiles(); token++) {
        if ((written & 1L << token) != 0L) {
          continue;
        }
        for (TileField field : fields) {
          for (int repeat = 0; repeat < encoder.format.tile().spec(field).repeats(); repeat++) {
            assertEquals(
                encoder.tile(token, field, repeat),
                0,
                field + " of token " + token + " without a discard, decision " + decisions);
          }
        }
      }
      withoutDiscards += written == 0L ? 1 : 0;
      decisions++;
    }

    /** 1 つの牌のトークンを、その牌を立直せずに打つ手の遷移と比べる。 */
    private void discard(Observation read, int token, int action, boolean declarable) {
      assertEquals(read.transitionsOf(read.representative(action)), 1, "discard transitions");
      int transition = encoder.column(action, ActionColumn.FIRST_TRANSITION);
      String where = read.action(action) + ", decision " + decisions;
      assertTrue(encoder.tile(token, TileField.DISCARD_SHANTEN) > 0, "shanten of " + where);
      assertEquals(
          encoder.tile(token, TileField.DISCARD_SHANTEN),
          encoder.transition(transition, TransitionField.SHANTEN),
          "shanten of " + where);
      assertEquals(
          encoder.tile(token, TileField.DISCARD_UKEIRE_KINDS),
          encoder.transition(transition, TransitionField.UKEIRE_KINDS),
          "ukeire kinds of " + where);
      assertEquals(
          encoder.tile(token, TileField.DISCARD_WAIT_KINDS),
          encoder.transition(transition, TransitionField.WAIT_KINDS),
          "wait kinds of " + where);
      assertEquals(
          encoder.tile(token, TileField.DISCARD_FURITEN),
          encoder.transition(transition, TransitionField.FURITEN),
          "furiten of " + where);
      assertEquals(
          encoder.tile(token, TileField.DISCARD_DORA),
          encoder.transition(transition, TransitionField.DORA),
          "dora of " + where);
      assertEquals(
          (float) encoder.tile(token, TileField.DISCARD_TENPAI),
          encoder.discardExact(transition, DiscardExact.TENPAI),
          0f,
          "tenpai of " + where);
      assertEquals(
          encoder.tile(token, TileField.DISCARD_RIICHI), declarable ? 1 : 0, "riichi of " + where);
      TransitionScalar[] hits = {
        TransitionScalar.HIT_WITHIN_1, TransitionScalar.HIT_WITHIN_2, TransitionScalar.HIT_WITHIN_3
      };
      int previous = 0;
      for (int draws = 0; draws < hits.length; draws++) {
        int level = encoder.tile(token, TileField.DISCARD_HIT_WITHIN, draws);
        assertEquals(
            (float) level / InputSchema.PROBABILITY_LEVELS,
            encoder.transitionScalar(transition, hits[draws]),
            0.5f / InputSchema.PROBABILITY_LEVELS + 1f / 512,
            "hit within " + (draws + 1) + " draws of " + where);
        assertTrue(level >= previous, "hit levels of " + where);
        previous = level;
      }
      float unit = encoder.format.tile().spec(TileField.DISCARD_LIVE_WAITS).unit();
      assertEquals(
          encoder.tile(token, TileField.DISCARD_LIVE_WAITS) / unit,
          encoder.discardExact(transition, DiscardExact.LIVE_WAITS),
          0f,
          "live waits of " + where);
      assertEquals(
          encoder.tile(token, TileField.DISCARD_LIVE_RON_YAKU_WAITS) / unit,
          encoder.transitionScalar(transition, TransitionScalar.LIVE_RON_YAKU_WAITS),
          0f,
          "live ron yaku waits of " + where);
      assertEquals(
          encoder.tile(token, TileField.DISCARD_LIVE_TSUMO_YAKU_WAITS) / unit,
          encoder.transitionScalar(transition, TransitionScalar.LIVE_TSUMO_YAKU_WAITS),
          0f,
          "live tsumo yaku waits of " + where);
      discards++;
      tenpai += encoder.tile(token, TileField.DISCARD_TENPAI);
      yakuWaits += encoder.tile(token, TileField.DISCARD_LIVE_RON_YAKU_WAITS) > 0 ? 1 : 0;
      furiten += encoder.tile(token, TileField.DISCARD_FURITEN) > 0 ? 1 : 0;
      riichi += declarable ? 1 : 0;
    }

    private static long kinds(int[] actions) {
      long kinds = 0L;
      for (int kind = 0; kind < actions.length; kind++) {
        if (actions[kind] >= 0) {
          kinds |= Tiles.bit(kind);
        }
      }
      return kinds;
    }
  }
}
