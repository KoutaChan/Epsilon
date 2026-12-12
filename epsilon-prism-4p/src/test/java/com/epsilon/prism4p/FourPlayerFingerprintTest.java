package com.epsilon.prism4p;

import static com.epsilon.prism.input.InputSchema.FOUR_PLAYER;

import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.auxiliary.TargetSchema;
import com.epsilon.prism.model.PrismShape;
import org.testng.Assert;
import org.testng.annotations.Test;

/**
 * 四人打ちの形式のフィンガープリントを、公開した重みの model.json と保存したコホートのマニフェストに入っている値に固定する。公開した重みと
 * 保存したコホートが読めるかは、この値で決まる。補助のヘッドのフィンガープリントは四人打ちに固有の値を含むので、このモジュールで固定する。
 */
public class FourPlayerFingerprintTest {

  @Test
  public void formatFingerprintsStayTheSame() {
    Assert.assertEquals(FOUR_PLAYER.fingerprint(), "eeeb4f583cd2b92a");
    Assert.assertEquals(TargetSchema.of(Variant.TENHOU_4P).fingerprint(), "391be70aa4a7bf7b");
  }

  /** V4 の形式のフィンガープリントは、保存したネットワークのフィンガープリントのまま。 */
  @Test
  public void boardFormatFingerprintStaysTheSame() {
    Assert.assertEquals(
        new PrismShape.V4().inputFormat(FOUR_PLAYER).fingerprint(), "49e15491680368ac");
    Assert.assertEquals(
        TargetSchema.of(Variant.TENHOU_4P).outcomeFingerprint(), "58915d73cb08336d");
  }
}
