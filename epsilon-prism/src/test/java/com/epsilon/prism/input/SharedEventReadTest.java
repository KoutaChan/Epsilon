package com.epsilon.prism.input;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertSame;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.facts.SeatFacts;
import com.epsilon.agent.facts.TileCounts;
import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.prism.TableWalk;
import org.testng.annotations.Test;

/** イベントを一度に読んだ表の値が、それぞれの表で別々に読んだ値と一致する。 */
public class SharedEventReadTest {

  @Test(dataProvider = "variants", dataProviderClass = InputFormatTest.class)
  public void sharedReadGivesTheSeparateTables(Variant variant) {
    Walk walk = new Walk(variant);
    for (TableWalk.Policy policy : TableWalk.Policy.values()) {
      new TableWalk(variant, policy).run(9100 + policy.ordinal(), 3, walk);
    }
    assertTrue(walk.kans > 0 && walk.riichi > 0, "kans " + walk.kans + " riichi " + walk.riichi);
  }

  private static final class Walk implements TableWalk.Visitor {
    private final RowEncoder encoder;
    private final EventTable separateEvents;
    private final TileCounts separateTiles;
    private final SeatFacts separateSeats;
    private final EventTable sharedEvents;
    private final TileCounts sharedTiles;
    private final SeatFacts sharedSeats;
    private final int seats;

    private long decisions;
    private long kans;
    private long riichi;

    Walk(Variant variant) {
      encoder = new RowEncoder(InputFormat.of(variant, InputGeneration.V2));
      separateEvents = new EventTable(variant);
      separateTiles = new TileCounts(variant);
      separateSeats = new SeatFacts(variant);
      sharedEvents = new EventTable(variant);
      sharedTiles = new TileCounts(variant);
      sharedSeats = new SeatFacts(variant);
      seats = variant.seats();
    }

    @Override
    public void decision(Engine engine, int slot) {
      Observation o = encoder.capture(engine, slot);
      separateEvents.load(o);
      separateTiles.load(o);
      separateSeats.load(o);
      sharedEvents.load(o, sharedTiles, sharedSeats);
      String where = "decision " + decisions;
      events(where);
      tiles(where);
      seats(where);
      decisions++;
      kans += sharedEvents.kans();
      for (int seat = 0; seat < seats; seat++) {
        riichi += sharedSeats.riichiDeclaration(seat) >= 0 ? 1 : 0;
      }
    }

    private void events(String where) {
      EventTable a = separateEvents;
      EventTable b = sharedEvents;
      assertEquals(b.events(), a.events(), where);
      assertEquals(b.publicEvents(), a.publicEvents(), where);
      assertEquals(b.kans(), a.kans(), where);
      assertEquals(b.indicators(), a.indicators(), where);
      assertEquals(b.nagashiSeats(), a.nagashiSeats(), where);
      assertEquals(b.declaredSeats(), a.declaredSeats(), where);
      for (int e = 0; e < a.events(); e++) {
        assertSame(b.kind(e), a.kind(e), where);
        assertEquals(b.author(e), a.author(e), where);
        assertEquals(b.tile(e), a.tile(e), where);
        assertEquals(b.aka(e), a.aka(e), where);
        assertEquals(b.tsumogiri(e), a.tsumogiri(e), where);
        assertEquals(b.riichi(e), a.riichi(e), where);
        assertEquals(b.calledBy(e), a.calledBy(e), where);
        assertEquals(b.discardIndex(e), a.discardIndex(e), where);
        assertSame(b.meld(e), a.meld(e), where);
        assertEquals(b.link(e), a.link(e), where);
        assertEquals(b.position(e), a.position(e), where);
      }
      for (int p = 0; p < a.publicEvents(); p++) {
        assertEquals(b.entity(p), a.entity(p), where);
      }
      for (int k = 0; k < a.kans(); k++) {
        assertEquals(b.kanEvent(k), a.kanEvent(k), where);
      }
      for (int seat = 0; seat < seats; seat++) {
        assertEquals(b.discards(seat), a.discards(seat), where);
        assertEquals(b.lastDiscard(seat), a.lastDiscard(seat), where);
        assertEquals(b.riichiDeclaration(seat), a.riichiDeclaration(seat), where);
        assertEquals(b.meldCount(seat), a.meldCount(seat), where);
      }
    }

    private void tiles(String where) {
      TileCounts a = separateTiles;
      TileCounts b = sharedTiles;
      long doraKinds = 0L;
      for (int kind = 0; kind < Tiles.KINDS; kind++) {
        assertEquals(b.hand(kind), a.hand(kind), where);
        assertEquals(b.visible(kind), a.visible(kind), where);
        assertEquals(b.unseen(kind), a.unseen(kind), where);
        assertEquals(b.dora(kind), a.dora(kind), where);
        assertEquals(b.indicators(kind), a.indicators(kind), where);
        if (a.dora(kind) > 0) {
          doraKinds |= Tiles.bit(kind);
        }
      }
      assertEquals(b.totalUnseen(), a.totalUnseen(), where);
      assertEquals(b.handRed(), a.handRed(), where);
      assertEquals(b.unseenRed(), a.unseenRed(), where);
      assertEquals(a.doraKinds(), doraKinds, where);
      assertEquals(b.doraKinds(), doraKinds, where);
    }

    private void seats(String where) {
      SeatFacts a = separateSeats;
      SeatFacts b = sharedSeats;
      for (int seat = 0; seat < seats; seat++) {
        assertEquals(b.meldCount(seat), a.meldCount(seat), where);
        for (int index = 0; index < a.meldCount(seat); index++) {
          assertSame(b.meld(seat, index), a.meld(seat, index), where);
        }
        assertEquals(b.openMelds(seat), a.openMelds(seat), where);
        assertEquals(b.kans(seat), a.kans(seat), where);
        assertEquals(b.riichiDeclaration(seat), a.riichiDeclaration(seat), where);
        assertEquals(b.riverKinds(seat), a.riverKinds(seat), where);
        assertEquals(b.riichiSafe(seat), a.riichiSafe(seat), where);
        assertEquals(b.rank(seat), a.rank(seat), where);
      }
    }
  }
}
