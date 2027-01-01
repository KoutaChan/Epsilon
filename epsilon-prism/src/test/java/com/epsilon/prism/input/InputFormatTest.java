package com.epsilon.prism.input;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertSame;

import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputSchema.SeatField;
import com.epsilon.prism.input.InputSchema.TileField;
import com.epsilon.prism.input.InputSchema.TransitionField;
import java.util.Arrays;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

public class InputFormatTest {

  @DataProvider
  public static Variant[] variants() {
    return Variant.values();
  }

  @DataProvider
  public static InputGeneration[] generations() {
    return InputGeneration.values();
  }

  @DataProvider
  public static InputFormat[] formats() {
    return Arrays.stream(variants())
        .flatMap(v -> Arrays.stream(generations()).map(g -> InputFormat.of(v, g)))
        .toArray(InputFormat[]::new);
  }

  @Test
  public void variantAndGenerationIdentifyOneFormatAndFingerprint() {
    for (var format : formats()) {
      assertSame(InputFormat.of(format.variant(), format.generation()), format);
    }
    assertEquals(
        Arrays.stream(formats()).map(InputFormat::fingerprint).distinct().count(),
        (long) variants().length * generations().length);
  }

  @Test(dataProvider = "formats")
  public void theGenerationDeterminesTheSeatTileAndTransitionColumns(InputFormat format) {
    boolean board = format.generation() == InputGeneration.V4;
    assertEquals(format.seat().fields().contains(SeatField.OPEN_SUIT), !board);
    assertEquals(format.tile().fields().contains(TileField.TILE), !board);
    assertEquals(format.tile().fields().contains(TileField.RANK), board);
    assertEquals(format.tile().fields().contains(TileField.SUIT), board);
    assertEquals(format.tile().fields().contains(TileField.MELDS), board);
    assertEquals(format.tile().fields().contains(TileField.DISCARD_SHANTEN), board);
    assertEquals(format.transition().fields().contains(TransitionField.ABORTS), board);
  }

  @Test(dataProvider = "formats")
  public void candidateCodesFollowTheFixedKeysWithoutGaps(InputFormat format) {
    int segments = format.generation() == InputGeneration.V4 ? 2 + format.seats() : 0;
    var codes = format.candidateCodes();
    assertEquals(codes.slots().size(), segments);
    int column = format.fixedTokens();
    int rows = 0;
    for (var slot : codes.slots()) {
      assertEquals(slot.column(), column);
      assertEquals(slot.firstRow(), rows);
      column += format.tiles();
      rows += slot.rows();
    }
    assertEquals(format.width(Tensor.TRANSITION_CODE), column);
    assertEquals(codes.tableRows(), rows);
  }
}
