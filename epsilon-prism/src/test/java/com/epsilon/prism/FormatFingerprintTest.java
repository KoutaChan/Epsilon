package com.epsilon.prism;

import static com.epsilon.mahjong.rules.Variant.TENHOU_3P;
import static com.epsilon.mahjong.rules.Variant.TENHOU_4P;
import static com.epsilon.prism.input.InputGeneration.V2;
import static com.epsilon.prism.input.InputGeneration.V4;
import static org.testng.Assert.assertEquals;

import com.epsilon.agent.observe.ObservationSchema;
import com.epsilon.prism.input.InputFormat;
import org.testng.annotations.Test;

/** 配布した重みが読む観測と入力の形式を照合する。 */
public class FormatFingerprintTest {

  @Test
  public void observationSchemasMatchThePublishedFingerprints() {
    assertEquals(ObservationSchema.of(TENHOU_4P).fingerprint(), "bb3db98cb8b5b43a");
    assertEquals(ObservationSchema.of(TENHOU_3P).fingerprint(), "66529273ed75ef58");
  }

  @Test
  public void inputSchemasMatchThePublishedModelHeaders() {
    assertEquals(InputFormat.of(TENHOU_4P, V2).fingerprint(), "eeeb4f583cd2b92a");
    assertEquals(InputFormat.of(TENHOU_3P, V2).fingerprint(), "f22b982987b2d084");
    assertEquals(InputFormat.of(TENHOU_4P, V4).fingerprint(), "b65c2bd1c1cd7181");
  }
}
