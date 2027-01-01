package com.epsilon.prism.train.compare;

import static org.testng.Assert.assertEquals;

import com.epsilon.mahjong.rules.Variant;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.SplittableRandom;
import org.testng.annotations.Test;

/** 散らばりの見積もりは、条件ごとの平均に近づき、保存した所から同じ値で続く。 */
public class SpreadModelTest {

  private static final double[] UTILITIES = {1, .5, 0, -1};

  @Test
  public void theEstimateApproachesTheMeanOfEachCondition() {
    var net = new SpreadNet(3, 4);
    var random = new SplittableRandom(5);
    double[][] conditions = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    double[] means = {.2, 1, 5};
    for (int round = 0; round < 200; round++) {
      var rows = new ArrayList<SpreadNet.Row>();
      for (int i = 0; i < 1024; i++) {
        int condition = random.nextInt(3);
        double target = means[condition] * -Math.log(1 - random.nextDouble());
        rows.add(new SpreadNet.Row(conditions[condition], target, 1));
      }
      net.learn(rows);
    }
    for (int i = 0; i < means.length; i++) {
      assertEquals(net.predict(conditions[i]), means[i], .15 * means[i]);
    }
  }

  @Test
  public void aSavedNetContinuesWithTheSameValues() throws IOException {
    var net = new SpreadNet(2, 1);
    var row = new SpreadNet.Row(new double[] {.5, -1}, 2, 1);
    net.learn(List.of(row));
    var saved = new ByteArrayOutputStream();
    net.save(new DataOutputStream(saved));
    var restored = new SpreadNet(2, 9);
    restored.restore(new DataInputStream(new ByteArrayInputStream(saved.toByteArray())));
    net.learn(List.of(row));
    restored.learn(List.of(row));
    assertEquals(restored.weights(), net.weights());
  }

  @Test
  public void theVarianceIsUnbiased() {
    var model = new SpreadModel(Variant.TENHOU_4P, UTILITIES, 1);
    var ranks = new float[] {1, 0, 0, 0, 0, 0, 0, 1};
    var comparison =
        new Comparison(
            new long[0], 2, 0, Kind.DISCARD, 0, 1, new byte[] {0, 1}, ranks, new byte[6]);
    assertEquals(model.variance(comparison), 2);
  }
}
