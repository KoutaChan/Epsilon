package com.epsilon.prism.input;

import static com.epsilon.mahjong.rules.Variant.TENHOU_3P;
import static com.epsilon.prism.input.InputGeneration.V2;
import static com.epsilon.prism.input.InputGeneration.V4;

import com.epsilon.agent.facts.MahjongTileRelation;
import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.prism.TableWalk;
import com.epsilon.prism.input.EventTable.PublicEvent;
import com.epsilon.prism.input.FieldSpec.BoundedField;
import com.epsilon.prism.input.InputBlob.Axis;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputSchema.EventField;
import com.epsilon.prism.input.InputSchema.KeyBlock;
import com.epsilon.prism.input.InputSchema.SeatField;
import com.epsilon.prism.input.InputSchema.TileField;
import com.epsilon.prism.input.TileKeyCode.Digit;
import com.epsilon.prism.input.TileRelations.CrossSuitDelta;
import java.util.Arrays;
import org.testng.Assert;
import org.testng.annotations.Test;

public class SchemaTest {

  @Test(dataProvider = "variants", dataProviderClass = InputFormatTest.class)
  public void encodedDecisionHistoryMatchesReference(Variant variant) throws Exception {
    InputSamples.assertHistory(InputFormat.of(variant, V2));
  }

  @Test(dataProvider = "variants", dataProviderClass = InputFormatTest.class)
  public void v2BytesMatchThePublishedBatch(Variant variant) throws Exception {
    InputSamples.assertBaseBytes(
        InputFormat.of(variant, V2),
        variant == TENHOU_3P
            ? "c20bfc89177f020211a630d2af10254ffd63a119fda161395077457a8b3ecd8c"
            : "b07d232f9e7fc5734b8dd22f1f97f689c03026d456fa831d7c3aa36a293f3002");
  }

  @Test(dataProvider = "formats", dataProviderClass = InputFormatTest.class)
  public void columnsAndNamespacesHaveNoGapsOrOverlaps(InputFormat format) {
    assertPartition(format.round());
    assertPartition(format.seat());
    assertPartition(format.tile());
    assertPartition(format.event());
    assertPartition(format.transition());
    assertPartition(format.relation());
  }

  @Test(dataProvider = "formats", dataProviderClass = InputFormatTest.class)
  public void keyCodesFillTheirBlocksWithinOneByte(InputFormat format) {
    int key = 0;
    int code = 0;
    for (KeyBlock keyBlock : KeyBlock.values()) {
      var block = format.block(keyBlock);
      Assert.assertEquals(block.firstKey(), key, keyBlock.name());
      Assert.assertEquals(block.firstCode(), code, keyBlock.name());
      key += block.keys();
      code += block.codes();
    }
    Assert.assertEquals(format.keys().count(), key);
    Assert.assertEquals(format.keys().codes(), code);
    Assert.assertTrue(code <= FieldSpec.MAX_VOCABULARY);
    Assert.assertEquals(format.seatCode(0, false), format.block(KeyBlock.SEAT).firstCode());
    Assert.assertEquals(
        format.seatCode(format.seats() - 1, true),
        format.block(KeyBlock.SEAT).firstCode() + format.block(KeyBlock.SEAT).codes() - 1);
  }

  @Test(dataProvider = "variants", dataProviderClass = InputFormatTest.class)
  public void candidateCodesMatchPublicTileAndSeatFactsAcrossRows(Variant variant) {
    var format = InputFormat.of(variant, V4);
    var batch = InputSamples.encode(format);
    var plan = batch.plan();
    var blob = batch.blob();
    int keys = format.fixedTokens();
    int tiles = format.tiles();
    int keyWidth = format.width(Tensor.TRANSITION_CODE);
    int ownRiver = format.tile().column(TileField.OWN_RIVER);
    int dora = format.tile().column(TileField.DORA);
    int riichi = format.seat().column(SeatField.RIICHI);
    int doraRadix = format.tile().spec(TileField.DORA).vocabulary();
    int north = format.tileTokens().nukiDoraToken();
    int usedUkeire = 0;
    for (int row = 0; row < plan.rows(); row++) {
      for (int tr = plan.firstTransition(row);
          tr < plan.firstTransition(row) + plan.transitions(row);
          tr++) {
        int start = plan.offset(Tensor.TRANSITION_CODE) + tr * keyWidth;
        for (int t = 0; t < tiles; t++) {
          int code =
              Byte.toUnsignedInt(blob.get(start + keys - tiles + t))
                  - format.block(KeyBlock.TILE).firstCode();
          var space = format.tileKeyCode().space();
          int ukeire = space.digit(code, Digit.UKEIRE);
          usedUkeire += ukeire;
          int tile = plan.offset(Tensor.TILE_CATEGORY) + (row * tiles + t) * format.tile().width();
          Assert.assertEquals(blob.get(start + keys + t), ukeire * 2 + blob.get(tile + ownRiver));
          Assert.assertEquals(
              blob.get(start + keys + tiles + t),
              ukeire * doraRadix + blob.get(tile + dora) - (t == north ? 1 : 0));
          for (int s = 0; s < format.seats(); s++) {
            int seat =
                plan.offset(Tensor.SEAT_CATEGORY)
                    + (row * format.seats() + s) * format.seat().width();
            int ready = blob.get(seat + riichi) > 1 ? 1 : 0;
            int seg = Byte.toUnsignedInt(blob.get(start + keys + (2 + s) * tiles + t));
            Assert.assertEquals(seg & 1, ready);
            Assert.assertEquals(
                seg >> 3,
                (space.digit(code, Digit.WAIT_CLASS) > 0 ? 2 : 0)
                    + space.digit(code, Digit.DISCARDED));
            if (s > 0) {
              Assert.assertEquals(
                  (seg >> 1) & 3, blob.get(tile + format.tile().column(TileField.SAFETY, s - 1)));
            } else {
              Assert.assertEquals(((seg >> 1) & 3) == 1, blob.get(tile + ownRiver) != 0);
            }
          }
        }
      }
    }
    Assert.assertTrue(usedUkeire > 0);
  }

  @Test(dataProvider = "variants", dataProviderClass = InputFormatTest.class)
  public void publishedEventsStayUnchangedWhenMoreEventsArrive(Variant variant) {
    var format = InputFormat.of(variant, V4);
    var capture = new RowEncoder(format);
    int[] callsAndIndicators = new int[2];
    new TableWalk(variant, TableWalk.Policy.CALLS)
        .run(
            9101,
            1,
            new TableWalk.Visitor() {
              final byte[][] previous = new byte[format.seats()][];

              @Override
              public void roundEnd(Engine engine) {
                Arrays.fill(previous, null);
              }

              @Override
              public void decision(Engine engine, int slot) {
                Observation o = capture.encode(engine, slot);
                var plan = capture.batch.plan();
                var blob = capture.batch.blob();
                int cats = format.event().width();
                int attrs = format.relation().width();
                int stride = cats + Short.BYTES + attrs;
                byte[] history = new byte[o.publicEvents() * stride];
                for (int e = 0; e < o.publicEvents(); e++) {
                  int cat = plan.offset(Tensor.EVENT_CATEGORY) + e * cats;
                  int at = e * stride;
                  blob.get(cat, history, at, cats);
                  blob.get(
                      plan.offset(Tensor.EVENT_SCALAR) + e * Short.BYTES,
                      history,
                      at + cats,
                      Short.BYTES);
                  blob.get(
                      plan.offset(Tensor.RELATION) + (plan.tokenStart(Axis.EVENT) + e) * attrs,
                      history,
                      at + cats + Short.BYTES,
                      attrs);
                  if (capture.event(e, EventField.CALLED_BY) != 0) {
                    int kind = capture.event(e, EventField.KIND);
                    var kindValues = format.event().spec(EventField.KIND).values();
                    Enum<?> event = kindValues.get(kind - 1);
                    Assert.assertTrue(
                        event == PublicEvent.CHI
                            || event == PublicEvent.PON
                            || event == PublicEvent.DAIMINKAN,
                        "caller belongs to an open meld");
                    callsAndIndicators[0]++;
                  }
                }
                callsAndIndicators[1] += o.kanDoraIndicators();
                int seat = o.observer();
                if (previous[seat] != null) {
                  Assert.assertTrue(history.length >= previous[seat].length);
                  Assert.assertEquals(
                      Arrays.mismatch(
                          previous[seat],
                          0,
                          previous[seat].length,
                          history,
                          0,
                          previous[seat].length),
                      -1,
                      "public event prefix for seat " + seat);
                }
                previous[seat] = history;
              }
            });
    Assert.assertTrue(callsAndIndicators[0] > 0 && callsAndIndicators[1] > 0);
  }

  @Test(dataProvider = "formats", dataProviderClass = InputFormatTest.class)
  public void fixedTokensCoverTheRoundSeatsAndPlayableTileKinds(InputFormat format) {
    var variant = format.variant();
    Assert.assertEquals(format.seats(), variant.seats());
    Assert.assertEquals(format.tiles(), Long.bitCount(variant.tiles().kinds()));
    Assert.assertEquals(format.fixedTokens(), 1 + format.seats() + format.tiles());
    Assert.assertEquals(
        format.width(Tensor.ACTION_EXACT),
        Math.max(format.winFields().size(), InputSchema.RiichiExact.values().length));
  }

  @Test(dataProvider = "variants", dataProviderClass = InputFormatTest.class)
  public void tileTokensFollowThePlayableKindsInOrder(Variant variant) {
    TileTokens tokens = TileTokens.of(variant);
    int expected = 0;
    for (int kind = 0; kind < Tiles.KINDS; kind++) {
      if (variant == TENHOU_3P && kind >= Tiles.M2 && kind <= Tiles.M8) {
        int absent = kind;
        Assert.expectThrows(IllegalArgumentException.class, () -> tokens.token(absent));
      } else {
        Assert.assertEquals(tokens.token(kind), expected);
        Assert.assertEquals(tokens.kind(expected), kind);
        expected++;
      }
    }
    Assert.assertEquals(tokens.count(), expected);
    Assert.assertEquals(tokens.movableSuits(), variant == TENHOU_3P ? 0b110 : 0b111);
  }

  @Test(dataProvider = "formats", dataProviderClass = InputFormatTest.class)
  public void onlyV4DistinguishesNearbyRanksAcrossSuits(InputFormat format) {
    var tokens = format.tileTokens();
    int[] table = format.tileRelationTable();
    for (int q = 0; q < tokens.count(); q++) {
      int query = tokens.kind(q);
      for (int k = 0; k < tokens.count(); k++) {
        int key = tokens.kind(k);
        var relation = MahjongTileRelation.between(query, key);
        int expected = relation.ordinal();
        if (format.generation() == V4 && relation == MahjongTileRelation.CROSS_SUIT_OTHER) {
          int delta = Tiles.number(key) - Tiles.number(query);
          for (var added : CrossSuitDelta.values()) {
            if (added.delta() == delta) expected = added.id();
          }
        }
        int code = table[q * tokens.count() + k];
        Assert.assertEquals(code, expected);
      }
    }
  }

  /** 列が隙間なく 1 回ずつ使われ、名前空間が表の行を隙間なく 1 回ずつ覆うことを確かめる。語彙は u8 に収まる。 */
  private static <E extends Enum<E> & BoundedField> void assertPartition(TokenLayout<E> layout) {
    String type = layout.type().getSimpleName();
    int[] vocabularies = layout.columnVocabularies();
    int[] offsets = layout.columnOffsets();
    boolean[] columns = new boolean[layout.width()];
    boolean[] rows = new boolean[layout.tableSize()];
    for (E field : layout.fields()) {
      FieldSpec spec = layout.spec(field);
      Assert.assertTrue(spec.vocabulary() <= FieldSpec.MAX_VOCABULARY, field.name());
      for (int index = 0; index < spec.repeats(); index++) {
        int column = layout.column(field, index);
        Assert.assertFalse(columns[column], field.name() + " overlaps column " + column);
        columns[column] = true;
        Assert.assertEquals(vocabularies[column], spec.vocabulary(), field.name());
        for (int row = offsets[column]; row < offsets[column] + spec.vocabulary(); row++) {
          Assert.assertFalse(rows[row], field.name() + " overlaps row " + row);
          rows[row] = true;
        }
      }
    }
    for (int column = 0; column < columns.length; column++) {
      Assert.assertTrue(columns[column], type + " gap at column " + column);
    }
    for (int row = 0; row < rows.length; row++) {
      Assert.assertTrue(rows[row], type + " gap at row " + row);
    }
  }
}
