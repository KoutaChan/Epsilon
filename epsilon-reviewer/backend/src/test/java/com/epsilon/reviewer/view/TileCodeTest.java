package com.epsilon.reviewer.view;

import com.epsilon.mahjong.tile.Face;
import java.util.Arrays;
import org.testng.Assert;
import org.testng.annotations.Test;

public class TileCodeTest {
  @Test
  public void everyFaceHasOneCode() {
    for (Face face : Face.values()) {
      String code = TileCode.of(face.kind(), face.red());
      Assert.assertTrue(TileCode.isValid(code), code);
      Assert.assertSame(TileCode.face(code), face);
    }
  }

  /** 雀魂の書き方（0p・1z）は受け付けない。 */
  @Test
  public void otherSpellingsAreInvalid() {
    for (String code : Arrays.asList("0p", "1z", "6sr", "5", "5mR", "10m", "e", " 5m", "", null)) {
      Assert.assertFalse(TileCode.isValid(code), code);
      Assert.expectThrows(IllegalArgumentException.class, () -> TileCode.face(code));
    }
  }
}
