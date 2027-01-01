package com.epsilon.prism.play;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertNotNull;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.policy.ModelFamily;
import com.epsilon.agent.policy.PolicyOptions;
import com.epsilon.agent.policy.Series;
import com.epsilon.agent.runtime.Kernels;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.inference.PolicyCheckpoint;
import com.epsilon.prism.kernel.KernelLibrary;
import com.epsilon.prism.model.ModelHeader;
import com.epsilon.prism.model.PrismShape;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.List;
import java.util.Properties;
import org.testng.SkipException;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** 配布モデルが、固定した局面の全ての合法手に出す価値を、保存した値と照らす。 */
public class PublishedScoreTest {

  /** 保存した値。キーは「モデル.計算の仕方.精度」で、値は局面を「;」、手を空白で区切った FP32 のビット。 */
  private static final String REFERENCE = "published-scores.properties";

  @DataProvider
  public Object[] models() {
    var v2 = new PrismShape.V2(256, 512, 256, 2);
    var v3 = new PrismShape.V3(256, 512, 512, 768, 1536, 1024);
    return new PublishedModel[] {
      new PublishedModel("prism-v2b-v760", Variant.TENHOU_4P, v2),
      new PublishedModel("prism3p-u3-v413", Variant.TENHOU_3P, v3)
    };
  }

  @Test(dataProvider = "models")
  public void cpuMatchesEveryPublishedValueInFp32(PublishedModel model) throws IOException {
    var rows = positions(model);
    var expected = expected(model, "EAGER.FLOAT32");
    assertEquals(rows.size(), expected.size());
    var actual = scores(model, rows, new PolicyOptions("cpu", Precision.FLOAT32, 1, Kernels.EAGER));
    for (int row = 0; row < rows.size(); row++) {
      assertEquals(actual.get(row), expected.get(row), 5e-7f, "row " + row);
    }
  }

  /** BF16 の積和の丸め方は計算する装置によるので、全ての局面の手を合わせて比べる。 */
  @Test(dataProvider = "models")
  public void cpuStaysWithinOnePercentInBf16(PublishedModel model) throws IOException {
    var options = new PolicyOptions("cpu", Precision.BFLOAT16, 1, Kernels.EAGER);
    var actual = scores(model, positions(model), options);
    double distance = relativeRms(actual, expected(model, "EAGER.FLOAT32"));
    assertTrue(distance <= .01, "relative RMS " + distance);
  }

  @Test(groups = "gpu", dataProvider = "models")
  public void gpuWithoutKernelsStaysWithinOnePercentInBf16(PublishedModel model)
      throws IOException {
    var options = new PolicyOptions("gpu0", Precision.BFLOAT16, 1, Kernels.EAGER);
    var actual = scores(model, positions(model), options);
    double distance = relativeRms(actual, expected(model, "EAGER.FLOAT32"));
    assertTrue(distance <= .01, "relative RMS " + distance);
  }

  /** 専用のカーネルは、GPU の世代ごとに、いつも同じビットを返す。 */
  @Test(groups = "gpu", dataProvider = "models")
  public void kernelsMatchEveryPublishedBit(PublishedModel model) throws IOException {
    var options = new PolicyOptions("gpu0", Precision.BFLOAT16, 1, Kernels.NATIVE);
    var rows = positions(model);
    var actual = scores(model, rows, options);
    double distance = relativeRms(actual, expected(model, "EAGER.FLOAT32"));
    assertTrue(distance <= .01, "relative RMS " + distance);
    String architecture = KernelLibrary.architecture(0);
    String key = (architecture.startsWith("gfx") ? "HIP." : "CUDA.") + architecture + ".BFLOAT16";
    if (reference().getProperty(model.directory() + '.' + key) == null) {
      throw new SkipException("No published values for " + architecture);
    }
    var expected = expected(model, key);
    for (int row = 0; row < rows.size(); row++) {
      assertEquals(bits(actual.get(row)), bits(expected.get(row)), "row " + row);
    }
  }

  private static ObservationBatch positions(PublishedModel model) throws IOException {
    Path snapshot = model.snapshot();
    assertEquals(ModelHeader.read(new PolicyCheckpoint(snapshot).model()).shape(), model.shape());
    var rows = PublishedPositions.sample(model.variant());
    assertEquals(
        PublishedPositions.fingerprint(rows),
        reference().getProperty(model.directory() + ".inputs"));
    return rows;
  }

  private static List<float[]> scores(
      PublishedModel model, ObservationBatch rows, PolicyOptions options) throws IOException {
    var family = ModelFamily.of(Series.PRISM);
    try (var policy = family.open(model.snapshot(), model.variant(), options)) {
      var observation = new Observation(model.variant());
      var scores = new ArrayList<float[]>();
      for (int row = 0; row < rows.size(); row++) {
        scores.add(policy.evaluate(observation.bind(rows, row)).values().clone());
        assertEquals(scores.getLast().length, observation.legalActions(), "row " + row);
      }
      return scores;
    }
  }

  private static List<float[]> expected(PublishedModel model, String backend) throws IOException {
    String key = model.directory() + '.' + backend;
    String stored = reference().getProperty(key);
    assertNotNull(stored, key);
    var rows = new ArrayList<float[]>();
    for (String row : stored.split(";", -1)) {
      String[] bits = row.trim().split("\\s+");
      float[] values = new float[bits.length];
      for (int action = 0; action < bits.length; action++) {
        values[action] = Float.intBitsToFloat(HexFormat.fromHexDigits(bits[action]));
      }
      rows.add(values);
    }
    return rows;
  }

  private static Properties reference() throws IOException {
    var values = new Properties();
    try (var input = PublishedScoreTest.class.getResourceAsStream(REFERENCE)) {
      values.load(input);
    }
    return values;
  }

  private static int[] bits(float[] values) {
    int[] bits = new int[values.length];
    Arrays.setAll(bits, action -> Float.floatToRawIntBits(values[action]));
    return bits;
  }

  private static double relativeRms(List<float[]> actual, List<float[]> expected) {
    assertEquals(actual.size(), expected.size());
    double error = 0;
    double norm = 0;
    for (int row = 0; row < actual.size(); row++) {
      assertEquals(actual.get(row).length, expected.get(row).length, "row " + row);
      for (int action = 0; action < actual.get(row).length; action++) {
        double value = expected.get(row)[action];
        double difference = actual.get(row)[action] - value;
        error += difference * difference;
        norm += value * value;
      }
    }
    return Math.sqrt(error / norm);
  }
}
