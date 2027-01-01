package com.epsilon.prism.input;

import static com.epsilon.mahjong.rules.Variant.TENHOU_3P;
import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.facts.SeatFacts;
import com.epsilon.agent.facts.TileCounts;
import com.epsilon.agent.facts.WaitScores.Method;
import com.epsilon.agent.facts.WaitScores.WinningTile;
import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.action.Meld;
import com.epsilon.mahjong.engine.Boundary;
import com.epsilon.mahjong.engine.Decisions;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.engine.EngineDecisionKind;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.engine.SeatView;
import com.epsilon.mahjong.engine.TurnEvent;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.score.HandScorer;
import com.epsilon.mahjong.score.RiichiState;
import com.epsilon.mahjong.score.WinContext;
import com.epsilon.mahjong.score.WinScore;
import com.epsilon.mahjong.shape.HandShape;
import com.epsilon.mahjong.shape.ShapeAnalyzer;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.prism.TableWalk;
import com.epsilon.prism.input.InputBlob.ActionColumn;
import com.epsilon.prism.input.InputSchema.SeatField;
import com.epsilon.prism.input.InputSchema.TileField;
import com.epsilon.prism.input.InputSchema.TransitionField;
import com.epsilon.prism.input.WaitScoring.Stance;
import org.testng.annotations.Factory;
import org.testng.annotations.Test;

/** 遷移後の手牌、待ち、得点を同じルールのエンジンと照合する。 */
public class DerivationTest {
  private final InputFormat format;
  private final Variant variant;
  private final int seats;

  @Factory(dataProvider = "formats", dataProviderClass = InputFormatTest.class)
  public DerivationTest(InputFormat format) {
    this.format = format;
    variant = format.variant();
    seats = variant.seats();
  }

  private static final Method[] METHODS = Method.values();

  @Test
  public void transitionsMatchTheHandsAndWaitsScoredByTheEngine() {
    var check = new Derivations();
    new TableWalk(variant, TableWalk.Policy.GREEDY).run(variant == TENHOU_3P ? 510 : 500, 5, check);
    new TableWalk(variant, TableWalk.Policy.CALLS)
        .run(variant == TENHOU_3P ? 8210 : 8200, 5, check);
    assertTrue(check.engineHands > 0, "hands compared with the engine");
    assertTrue(check.callHands > 0, "hands after calls");
    assertTrue(check.kans > 0, "kan transitions");
    assertTrue(check.tenpai > 0, "tenpai hands");
    assertTrue(check.redWaits > 0, "red winning tiles");
    assertTrue(check.riichi > 0, "riichi transitions");
    if (variant == TENHOU_3P) {
      assertTrue(check.nukiHands > 0, "hands after north extraction");
      assertTrue(check.nukiWaits > 0, "waits scored with a taken-out north");
    }
  }

  /** Tokenizer が求めた値を、エンジンと総当たりで照合する。 */
  private final class Derivations implements TableWalk.Visitor {
    private final RowEncoder encoder = new RowEncoder(format);
    private final TileCounts tiles = new TileCounts(variant);
    private final SeatFacts seatFacts = new SeatFacts(variant);
    private final TransitionHands hands = new TransitionHands();
    private final ShapeAnalysis shapes = new ShapeAnalysis(variant);
    private final WaitScoring waits = new WaitScoring(variant);
    private final ShapeAnalyzer analyzer = new ShapeAnalyzer(variant);
    private final HandScorer scorer = new HandScorer();
    private final WinScore score = new WinScore();
    private final WinContext mine = new WinContext(variant);
    private final WinContext engineHand = new WinContext(variant);
    private final HandShape probe = new HandShape();
    private final RuleWorkspace ws = new RuleWorkspace(variant);
    private final int[] choices = new int[seats - 1];
    private long engineHands;
    private long callHands;
    private long nukiHands;
    private long kans;
    private long nukiWaits;
    private long tenpai;
    private long redWaits;
    private long riichi;

    @Override
    public void decision(Engine engine, int slot) {
      Decisions boundary = engine.decisions();
      int seat = boundary.seat(slot);
      Observation read = encoder.encode(engine, slot);
      tiles.load(read);
      seatFacts.load(read);
      SeatView view = engine.view(seat);
      for (int kind = 0; kind < Tiles.KINDS; kind++) {
        assertEquals(tiles.hand(kind), view.count(kind), "hand " + kind);
        assertEquals(tiles.visible(kind), view.visible(kind), "visible " + kind);
        assertEquals(
            tiles.unseen(kind),
            variant.tiles().copies(kind) - view.visible(kind) - view.count(kind),
            "unseen " + kind);
        if (variant.tiles().copies(kind) > 0) {
          int token = encoder.tokenizer.token(kind);
          assertEquals(
              encoder.tile(token, TileField.HAND), view.count(kind), "hand token of " + kind);
          assertEquals(
              encoder.tile(token, TileField.VISIBLE),
              view.visible(kind),
              "visible token of " + kind);
          assertEquals(
              encoder.tile(token, TileField.UNSEEN), tiles.unseen(kind), "unseen token of " + kind);
        }
      }
      if (variant == TENHOU_3P) {
        for (int other = 0; other < seats; other++) {
          assertEquals(
              encoder.seat(other, SeatField.NUKI),
              view.nuki(read.absoluteSeat(other)),
              "nuki of seat " + other);
        }
      }
      hands.load(read, tiles, seatFacts);
      shapes.reset();
      for (int action = 0; action < read.legalActions(); action++) {
        if (read.representative(action) == action) {
          for (int index = 0; index < read.transitionsOf(action); index++) {
            transition(engine, slot, read, action, index);
          }
        }
      }
    }

    /** 1 つの遷移の後の手・形・待ちの点を、エンジンと総当たりで照合する。 */
    private void transition(Engine engine, int slot, Observation read, int action, int index) {
      Action chosen = read.action(action);
      Action.Type type = chosen.type();
      AfterHand after = hands.move(action, index);
      kans +=
          type == Action.Type.DAIMINKAN || type == Action.Type.ANKAN || type == Action.Type.KAKAN
              ? 1
              : 0;
      if (TransitionHands.terminal(type)) {
        return;
      }
      String where = chosen + " #" + index;
      boolean compared = false;
      if (type == Action.Type.DAHAI
          || type == Action.Type.RIICHI_DAHAI
          || type == Action.Type.CHI
          || type == Action.Type.PON
          || type == Action.Type.NUKI) {
        compared = playOnCopy(engine, slot, action, hands.discard(), where);
        if (compared) {
          assertSameHand(after, where);
        }
      }
      if (after.effectiveTileCount() != HandShape.MAX_SIZE - 1) {
        return;
      }
      shapes.analyze(after, tiles, ShapeAnalysis.UNSHARED);
      long ukeire = shapeByBruteForce(after, where);
      int transition = encoder.column(action, ActionColumn.FIRST_TRANSITION) + index;
      assertEquals(
          encoder.transition(transition, TransitionField.SHANTEN), shapes.minimum() + 1, where);
      assertEquals(
          encoder.transition(transition, TransitionField.UKEIRE_KINDS),
          Long.bitCount(ukeire),
          where);
      long waitMask = shapes.waits();
      assertEquals(
          encoder.transition(transition, TransitionField.WAIT_KINDS),
          Long.bitCount(waitMask),
          where);
      if (waitMask == 0L || !compared) {
        return;
      }
      tenpai++;
      nukiWaits += after.nuki() > 0 ? 1 : 0;
      int seatWind = PublicSeatFacts.seatWindTile(read, 0);
      boolean declares = type == Action.Type.RIICHI_DAHAI && !read.beforeFirstDiscard(0);
      riichi += declares ? 1 : 0;
      waits.score(
          after, waitMask, tiles, read, seatWind, declares ? RiichiState.RIICHI : RiichiState.NONE);
      assertEquals(waits.waits(), Long.bitCount(waitMask), where);
      for (int wait = 0; wait < waits.waits(); wait++) {
        int kind = waits.waitTile(wait);
        waitPoints(read, wait, kind, seatWind, Stance.DAMA, RiichiState.NONE, where);
        if (declares) {
          waitPoints(read, wait, kind, seatWind, Stance.RIICHI, RiichiState.RIICHI, where);
        }
      }
    }

    /**
     * エンジンの写しで同じ手を打ち（ポンは鳴いた後の打牌まで）、その席の手を採点の条件に書く。ほかの席は見送る。優先の高いほかの席の手に
     * 鳴きが負けるなどして打てないときは false を返す。北抜きでは、補充を引いた後の手から補充の牌を除き、抜いた直後の 13 枚にする。
     */
    private boolean playOnCopy(Engine engine, int slot, int action, Action discard, String where) {
      Decisions boundary = engine.decisions();
      int seat = boundary.seat(slot);
      for (int other = 0; other < boundary.size(); other++) {
        choices[other] = other == slot ? action : passIndex(boundary, other);
        if (choices[other] < 0) {
          return false;
        }
      }
      Engine copy = engine.copy();
      Boundary reached = copy.commit(choices, ws);
      Action.Type type = Action.of(boundary.legal(slot, action)).type();
      if (type == Action.Type.CHI || type == Action.Type.PON) {
        if (reached != Boundary.DECISIONS) {
          return false;
        }
        Decisions next = copy.decisions();
        int nextSlot = next.slotOf(seat);
        assertTrue(nextSlot >= 0 && next.size() == 1, "the caller discards next at " + where);
        int index = -1;
        for (int legal = 0; legal < next.legalCount(nextSlot); legal++) {
          if (next.legal(nextSlot, legal) == discard.code()) {
            index = legal;
          }
        }
        assertTrue(index >= 0, "the call discard " + discard + " is legal at " + where);
        choices[nextSlot] = index;
        copy.commit(choices, ws);
        callHands++;
      }
      if (type == Action.Type.NUKI) {
        if (reached != Boundary.DECISIONS) {
          return false;
        }
        while (copy.decisions().kind(0) == EngineDecisionKind.NUKI_RESPONSE) {
          Decisions next = copy.decisions();
          for (int other = 0; other < next.size(); other++) {
            choices[other] = passIndex(next, other);
          }
          if (copy.commit(choices, ws) != Boundary.DECISIONS) {
            return false;
          }
        }
        assertEquals(copy.decisions().seat(0), seat, "the nuki seat draws next at " + where);
        nukiHands++;
      }
      SeatView view = copy.view(seat);
      engineHand.clear();
      copy.full().copyHand(seat, engineHand.hand());
      for (int meld = 0; meld < view.meldCount(seat); meld++) {
        engineHand.addMeld(Meld.of(view.meld(seat, meld)));
      }
      long red = 0L;
      for (long fives = Tiles.FIVES; fives != 0L; fives &= fives - 1) {
        int kind = Long.numberOfTrailingZeros(fives);
        if (view.holds(Tiles.physicalId(kind, Tiles.RED_COPY))) {
          red |= Tiles.bit(kind);
        }
      }
      if (type == Action.Type.NUKI) {
        TurnEvent drawn = view.last();
        engineHand.hand().remove(drawn.tile());
        if (drawn.red()) {
          red &= ~Tiles.bit(drawn.tile());
        }
      }
      engineHand.setRedFives(red);
      engineHand.setNuki(view.nuki(seat));
      // 表示牌は判断の時点のビューから読む（大明槓・加槓の後の槓ドラは、この打牌の後にめくれる）。
      SeatView before = engine.view(seat);
      for (int index = 0; index < before.indicatorCount(); index++) {
        engineHand.addIndicator(Tiles.kind(before.indicator(index)));
      }
      engineHands++;
      return true;
    }

    /** 手を打った後の手を、エンジンの写しの手（{@link #playOnCopy} が書いたもの）と照合する。 */
    private void assertSameHand(AfterHand after, String where) {
      mine.clear();
      after.writeTo(mine);
      for (int kind = 0; kind < Tiles.KINDS; kind++) {
        assertEquals(
            mine.hand().count(kind), engineHand.hand().count(kind), where + " kind " + kind);
      }
      assertEquals(mine.hand().melds(), engineHand.hand().melds(), where);
      assertEquals(mine.meldCount(), engineHand.meldCount(), where);
      for (int meld = 0; meld < mine.meldCount(); meld++) {
        assertEquals(mine.meld(meld), engineHand.meld(meld), where + " meld " + meld);
      }
      assertEquals(mine.redFives(), engineHand.redFives(), where + " red");
      assertEquals(mine.nuki(), engineHand.nuki(), where + " nuki");
      int dora =
          Long.bitCount(engineHand.redFives()) + engineHand.nuki() * (1 + tiles.dora(Tiles.PEI));
      for (int kind = 0; kind < Tiles.KINDS; kind++) {
        dora += engineHand.hand().count(kind) * tiles.dora(kind);
      }
      for (int meld = 0; meld < engineHand.meldCount(); meld++) {
        Meld m = engineHand.meld(meld);
        dora += m.red() ? 1 : 0;
        for (int tile = 0; tile < m.size(); tile++) {
          dora += tiles.dora(m.tile(tile));
        }
      }
      assertEquals(after.dora(), dora, where + " dora");
    }

    /** 形を総当たりで照合し、受け入れの種類を返す。ルールで使わない種類は受け入れにならない。 */
    private long shapeByBruteForce(AfterHand after, String where) {
      HandShape shape = after.shape();
      boolean concealed = shape.melds() == 0;
      int standard = analyzer.standardShanten(shape);
      int chiitoi = concealed ? ShapeAnalyzer.chiitoitsuShanten(shape) : 0;
      int kokushi = concealed ? ShapeAnalyzer.kokushiShanten(shape) : 0;
      int minimum = concealed ? Math.min(standard, Math.min(chiitoi, kokushi)) : standard;
      assertEquals(shapes.minimum(), minimum, where);
      assertEquals(shapes.standard(), standard, where);
      assertEquals(shapes.chiitoi(), chiitoi, where);
      assertEquals(shapes.kokushi(), kokushi, where);
      assertEquals(shapes.special(), concealed, where);
      long ukeire = 0L;
      for (int kind = 0; kind < Tiles.KINDS; kind++) {
        if (variant.tiles().copies(kind) == 0 || held(after, kind) >= Tiles.COPIES) {
          continue;
        }
        probe.copyFrom(shape);
        probe.add(kind);
        if (analyzer.shanten(probe) < minimum) {
          ukeire |= Tiles.bit(kind);
        }
      }
      assertEquals(shapes.ukeire(), ukeire, where);
      assertEquals(shapes.waits(), minimum == 0 ? ukeire : 0L, where);
      int live = liveOf(ukeire);
      assertEquals(shapes.liveUkeire(), live, where);
      int total = tiles.totalUnseen();
      for (int draws = 1; draws <= 3; draws++) {
        double miss = 1.0;
        for (int draw = 0; draw < draws; draw++) {
          miss *= Math.max(0, total - live - draw) / (double) (total - draw);
        }
        float expected = live == 0 ? 0f : (float) (1.0 - miss);
        assertEquals(shapes.hitWithin(draws), expected, 1e-6f, where + " within " + draws);
      }
      return ukeire;
    }

    /** 待ちの点を、エンジンの写しの手を直に採点した値と照合する。 */
    private void waitPoints(
        Observation read,
        int wait,
        int kind,
        int seatWind,
        Stance stance,
        RiichiState state,
        String where) {
      engineHand.setWinds(seatWind, read.roundWindTile());
      engineHand.setRiichi(state, false);
      long handRed = engineHand.redFives();
      boolean exhausted =
          engineHand.hand().count(kind) + meldHeld(engineHand, kind) >= Tiles.COPIES;
      boolean red = !exhausted && Tiles.contains(tiles.unseenRed() & ~handRed, kind);
      for (Method method : METHODS) {
        int base = 0;
        int han = 0;
        if (!exhausted) {
          engineHand.setWin(
              kind, method == Method.RON ? WinContext.Source.RON : WinContext.Source.TSUMO);
          if (scorer.score(engineHand, score)) {
            base = score.base();
            han = score.han();
          }
        }
        assertEquals(
            waits.basePoints(wait, stance, method, WinningTile.PLAIN),
            base,
            where + " " + method + " " + engineHand);
        assertEquals(waits.han(wait, stance, method, WinningTile.PLAIN), han, where + " " + method);
        if (red) {
          engineHand.setRedFives(handRed | Tiles.bit(kind));
          int redBase = scorer.score(engineHand, score) ? score.base() : 0;
          engineHand.setRedFives(handRed);
          assertEquals(
              waits.basePoints(wait, stance, method, WinningTile.RED),
              redBase,
              where + " red " + method);
          redWaits++;
        } else {
          assertEquals(
              waits.basePoints(wait, stance, method, WinningTile.RED), 0, where + " red " + method);
        }
      }
    }

    private int liveOf(long kinds) {
      int live = 0;
      for (long rest = kinds; rest != 0L; rest &= rest - 1) {
        live += tiles.unseen(Long.numberOfTrailingZeros(rest));
      }
      return live;
    }
  }

  /** 判断する席の合法手のうち、見送りの手が何番目か（無ければ −1）。 */
  private static int passIndex(Decisions boundary, int slot) {
    for (int index = 0; index < boundary.legalCount(slot); index++) {
      if (Action.of(boundary.legal(slot, index)).type() == Action.Type.PASS) {
        return index;
      }
    }
    return -1;
  }

  /** 純手牌と面子と抜いた北にある、その種類の牌の枚数。 */
  private static int held(AfterHand hand, int kind) {
    int held = hand.count(kind) + (kind == Tiles.PEI ? hand.nuki() : 0);
    for (int index = 0; index < hand.meldCount(); index++) {
      Meld meld = hand.meld(index);
      for (int tile = 0; tile < meld.size(); tile++) {
        held += meld.tile(tile) == kind ? 1 : 0;
      }
    }
    return held;
  }

  private static int meldHeld(WinContext context, int kind) {
    int held = 0;
    for (int index = 0; index < context.meldCount(); index++) {
      Meld meld = context.meld(index);
      for (int tile = 0; tile < meld.size(); tile++) {
        held += meld.tile(tile) == kind ? 1 : 0;
      }
    }
    return held;
  }
}
