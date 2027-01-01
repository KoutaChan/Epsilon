package com.epsilon.prism.train.learn;

import static org.testng.Assert.assertTrue;

import ai.djl.ndarray.types.DataType;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.model.SmallModel;
import java.util.List;
import org.testng.annotations.Test;

public class GradientReferenceTest {
  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void finishFadeStopsTheTrunkSignalButKeepsTheHeadGradient(Variant variant) {
    var shape = SmallModel.published(1);
    var layout = new Parameters(shape, shape.format(variant));
    for (var type : List.of(DataType.FLOAT32, DataType.BFLOAT16)) {
      var live = GradientReference.of(variant, type, false);
      var cool = GradientReference.of(variant, type, true);
      var a = live.gradients().main();
      var b = cool.gradients().main();
      for (String name :
          List.of(
              "finish.own",
              "finish.norm",
              "placement.hidden",
              "gates.hidden",
              "discardValue.hidden",
              "encoder0.qkv")) {
        var tensor = layout.get(name);
        double sum = 0;
        double gap = 0;
        for (int i = tensor.start(); i < tensor.start() + tensor.size(); i++) {
          sum += Math.abs(a[i]);
          gap += Math.abs(a[i] - b[i]);
        }
        assertTrue(
            sum > 0 && Double.isFinite(sum),
            name + " " + type + " L1=" + sum + " score=" + live.objective());
        if (name.startsWith("encoder")) assertTrue(gap > 0, name);
        else assertTrue(gap == 0, name);
      }
    }
  }
}
