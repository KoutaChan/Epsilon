package com.epsilon.prism.model;

import static com.epsilon.mahjong.rules.Variant.TENHOU_3P;
import static com.epsilon.mahjong.rules.Variant.TENHOU_4P;
import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.input.BatchPlan;
import java.util.Arrays;
import java.util.List;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

public class KernelDeclarationTest {

  @DataProvider
  public static Object[][] shapes() {
    return new Object[][] {
      {new PrismShape.V2(256, 512, 256, 2), TENHOU_4P, 0},
      {new PrismShape.V3(256, 512, 512, 768, 1536, 1024), TENHOU_3P, 0},
      {SmallModel.published(1), TENHOU_4P, 1},
      {SmallModel.published(3), TENHOU_3P, 1},
    };
  }

  @Test(dataProvider = "shapes")
  public void declaresTheKindTheRulesAndTheCapacityAsIntegers(
      PrismShape shape, Variant variant, int kind) {
    var header = new SmallModel(variant, shape).header();
    var capacity = BatchPlan.Capacity.of(header.format(), 32);
    int[] values = KernelDeclaration.of(header, capacity);
    assertEquals(
        Arrays.stream(values).limit(3).boxed().toList(),
        List.of(kind, variant.seats(), header.format().tiles()));
    assertEquals(
        Arrays.stream(values).skip(values.length - 5).boxed().toList(),
        List.of(
            capacity.rows(),
            capacity.events(),
            capacity.transitions(),
            capacity.actions(),
            BatchPlan.maxBytes(header.format(), capacity)));
  }

  @Test
  public void missingKernelsNameTheRuleAndShapeAndSuggestEager() {
    reject(TENHOU_3P, new PrismShape.V2(256, 512, 256, 2), "TENHOU_4P");
    reject(TENHOU_4P, new PrismShape.V3(256, 512, 512, 768, 1536, 1024), "TENHOU_3P");
    reject(TENHOU_4P, new PrismShape.V2(256, 512, 256, 4), "depth=2");
    reject(TENHOU_4P, SmallModel.V2, "hidden=256");
    reject(TENHOU_3P, SmallModel.v4(1), "river=48");
  }

  private static void reject(Variant variant, PrismShape shape, String required) {
    var header = new SmallModel(variant, shape).header();
    var capacity = BatchPlan.Capacity.of(header.format(), 32);
    String message =
        expectThrows(IllegalArgumentException.class, () -> KernelDeclaration.of(header, capacity))
            .getMessage();
    assertTrue(message.contains(variant.name()), message);
    assertTrue(message.contains(shape.toString()), message);
    assertTrue(message.contains(required), message);
    assertTrue(message.contains("NATIVE"), message);
    assertTrue(message.contains("use EAGER kernels"), message);
  }

  @Test
  public void writesTheConstantsAsFloatBits() {
    var header = new SmallModel(TENHOU_4P, SmallModel.published(2)).header();
    int[] values = KernelDeclaration.of(header, BatchPlan.Capacity.of(header.format(), 32));
    assertEquals(Float.intBitsToFloat(values[values.length - 7]), (float) header.shape().epsilon());
    assertEquals(Float.intBitsToFloat(values[values.length - 6]), TransitionNetwork.TEMPERATURE);
  }
}
