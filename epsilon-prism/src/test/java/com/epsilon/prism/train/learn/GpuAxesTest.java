package com.epsilon.prism.train.learn;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;

import ai.djl.Device;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.pytorch.engine.PtEngine;
import com.epsilon.base.torch.Torch;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.kernel.TrainingKernels;
import com.epsilon.prism.model.SmallModel;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Set;
import java.util.SplittableRandom;
import org.testng.annotations.Test;

/** GPU の主軸の 1 歩を、同じ状態から素の Java で進めた物と照合する。 */
public final class GpuAxesTest {

  /** 照合する更新。主軸を求め直した後と、二乗平均を変えない更新（66・67 回目）を含む。 */
  private static final Set<Integer> CHECKED = Set.of(1, 2, 9, 17, 65, 66, 67);

  /** 行列ごとの名前と形。偏りの項は、名前の数字が同じベクトル。 */
  private record Matrix(String name, int rows, int columns, int offset, boolean scaled) {}

  private static float[] normal(SplittableRandom random, long count, double scale) {
    var values = new float[Math.toIntExact(count)];
    for (int i = 0; i < values.length; i++) values[i] = (float) (scale * random.nextGaussian());
    return values;
  }

  private static void write(float[] values, NDArray target) {
    try (var source = target.getManager().create(values)) {
      source.copyTo(target);
    }
  }

  /** 動いた量の大きさに対する、ずれの大きさ。 */
  private static double apart(NDArray expected, NDArray actual, NDArray before) {
    float[] a = expected.toFloatArray();
    float[] b = actual.toFloatArray();
    float[] c = before.toFloatArray();
    double error = 0;
    double moved = 0;
    for (int i = 0; i < a.length; i++) {
      error += Math.pow(a[i] - (double) b[i], 2);
      moved += Math.pow(a[i] - (double) c[i], 2);
    }
    return Math.sqrt(error / Math.max(moved, 1e-30));
  }

  /** GPU で進める前の列を写し、素の Java で同じ 1 歩を進めて比べる。 */
  private static final class Checked implements GradientAxes.Kernel {
    private final NDManager owner;
    private final FlatParameters parameters;
    private final GradientAxes.State state;
    private final GpuAxes kernel;
    private int time;

    Checked(
        NDManager owner,
        TrainingKernels kernels,
        FlatParameters parameters,
        GradientAxes.State state) {
      this.owner = owner;
      this.parameters = parameters;
      this.state = state;
      kernel = new GpuAxes(owner, kernels, parameters, state);
    }

    @Override
    public void step(AdamStep adam, float keep) {
      if (!CHECKED.contains(++time)) {
        kernel.step(adam, keep);
        return;
      }
      assertEquals(keep < 0, time > 65, "Unexpected schedule of the squares");
      try (var scope = owner.newSubManager()) {
        var changed = List.of(parameters.weights, state.first(), state.second(), state.squares());
        var before = new ArrayList<NDArray>();
        var plain = new ArrayList<NDArray>();
        for (var x : changed) {
          before.add(own(scope, x.duplicate()));
          plain.add(own(scope, x.duplicate()));
        }
        var own =
            new GradientAxes.State(
                state.blocks(),
                state.turned(),
                state.order(),
                state.rates(),
                plain.get(1),
                plain.get(2),
                state.bases(),
                plain.get(3),
                state.means(),
                state.scales());
        new PlainAxes(plain.get(0), own(scope, parameters.gradients.duplicate()), own)
            .step(adam, keep);
        kernel.step(adam, keep);
        var errors = new double[changed.size()];
        for (int i = 0; i < errors.length; i++)
          errors[i] = apart(plain.get(i), changed.get(i), before.get(i));
        assertTrue(errors[0] < 2e-3, "The weights moved differently");
        assertTrue(errors[1] < 1e-4 && errors[2] < 1e-4, "The moments moved differently");
        assertTrue(keep < 0 ? errors[3] == 0 : errors[3] < 1e-4, "The squares moved differently");
        var rounded = own(scope, parameters.weights.toType(DataType.BFLOAT16, false));
        assertEquals(values(scope, parameters.rounded), values(scope, rounded));
        assertEquals(own(scope, parameters.gradients.abs()).max().getFloat(), 0);
      }
    }

    private static float[] values(NDManager scope, NDArray rounded) {
      return own(scope, rounded.toType(DataType.FLOAT32, false)).toFloatArray();
    }
  }

  /** 打つ価値の 1 歩を、倍精度の式で進めた物と照合する。入力の平均を測る歩と測らない歩が交ざり、途中で状態を写して続ける。 */
  private static void actor(NDManager owner, TrainingKernels kernels, SplittableRandom random)
      throws IOException {
    double rate = 2e-4;
    double offset = 15;
    int rows = 16;
    int measured = 50;
    float[] start = normal(random, ValueLayout.SIZE, .02);
    var layers = ActorLayer.layers();
    double[] weights = new double[start.length];
    double[] first = weights.clone();
    double[] second = weights.clone();
    for (int i = 0; i < weights.length; i++) weights[i] = start[i];
    var means = new double[Arrays.stream(layers).mapToInt(ActorLayer::inputs).sum()];
    var actor = new ValueUpdate(owner, start);
    int seen = 0;
    for (int time = 1; time <= 24; time++) {
      if (time == 13) {
        var saved = new ByteArrayOutputStream();
        actor.save(new DataOutputStream(saved));
        actor = new ValueUpdate(owner, start);
        actor.restore(new DataInputStream(new ByteArrayInputStream(saved.toByteArray())), time - 1);
      }
      boolean measures = time % 4 == 1;
      var columns = actor.columns(measures ? measured : 0);
      if (measures) {
        var sums = normal(random, means.length, .5 * measured);
        write(sums, columns.centers());
        double keep = seen / (seen + 1.);
        seen++;
        for (int j = 0; j < means.length; j++)
          means[j] = keep * means[j] + (1 - keep) * sums[j] / measured;
      }
      var total = normal(random, weights.length, rows * .1);
      write(total, columns.gradient());
      var adam = AdamStep.of(Examples.ADAM, rows, time, .7);
      actor.step(kernels, adam, rate, offset);
      // 重みの勾配から、入力の平均を通った分を引き、重みの歩で出力の平均がずれる分を、偏りの項の歩から引く。
      var moves = new double[weights.length];
      for (int i = 0; i < moves.length; i++) moves[i] = total[i];
      int from = 0;
      for (var layer : layers) {
        for (int i = 0; i < layer.outputs(); i++) {
          int row = layer.row(i);
          for (int j = 0; j < layer.inputs(); j++) {
            moves[row + j] -= moves[row + layer.inputs()] * means[from + j];
          }
        }
        from += layer.inputs();
      }
      for (int i = 0; i < moves.length; i++) {
        double gradient = moves[i] * adam.inverseRows();
        first[i] = adam.beta1() * first[i] + adam.firstWeight() * gradient;
        second[i] = adam.beta2() * second[i] + adam.secondWeight() * gradient * gradient;
        double size = Math.sqrt(second[i] * adam.secondScale()) + adam.epsilon();
        moves[i] = first[i] * adam.firstScale() / size * rate * adam.scale();
      }
      from = 0;
      for (var layer : layers) {
        for (int i = 0; i < layer.outputs(); i++) {
          int row = layer.row(i);
          int bias = row + layer.inputs();
          moves[bias] *= offset;
          for (int j = 0; j < layer.inputs(); j++) moves[bias] -= moves[row + j] * means[from + j];
        }
        from += layer.inputs();
      }
      for (int i = 0; i < moves.length; i++) weights[i] += moves[i];
      assertEquals(own(owner, columns.gradient().abs()).max().getFloat(), 0);
    }
    float[] actual = actor.columns(0).weights().toFloatArray();
    double error = 0;
    double moved = 0;
    for (int i = 0; i < weights.length; i++) {
      error += Math.pow(weights[i] - actual[i], 2);
      moved += Math.pow(weights[i] - start[i], 2);
    }
    assertTrue(error < 1e-6 * moved, "The actor moved differently");
  }

  private static NDArray own(NDManager scope, NDArray x) {
    x.attach(scope);
    return x;
  }

  @Test(groups = "gpu", dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void matchesReferenceUpdate(Variant variant) throws IOException {
    // q・k・v に分かれる行列、小さく分かれる行列、偏りの項を分け合う行列、半端な辺、偏りの項の無い行列、列の倍率。
    var matrices =
        List.of(
            new Matrix("encoder0.qkv", 3 * 128, 256, 0, false),
            new Matrix("up", 512, 256, 1, false),
            new Matrix("project", 256, 1024, 2, false),
            new Matrix("entry", 256, 60, 2, true),
            new Matrix("odd", 50, 90, 3, false),
            new Matrix("alone", 77, 41, -1, true));
    int[] offsets = {3 * 128, 512, 256, 50, 7, 1000};
    var random = new SplittableRandom(23);
    try (var owner = Torch.manager(Device.gpu(0));
        var stream = ((PtEngine) owner.getEngine()).newStream(owner.getDevice());
        var ignored = stream.openScope()) {
      var kernels = new TrainingKernels(0, stream.getId(), variant.seats());
      var places = new ArrayList<Integer>();
      int total = 0;
      for (var m : matrices) {
        var shape = new Shape(m.rows, m.columns);
        places.add(total);
        total += (int) shape.size();
      }
      var starts = new int[offsets.length];
      for (int i = 0; i < offsets.length; i++) {
        starts[i] = total;
        total += offsets[i];
      }
      var slots = new ArrayList<AxisLayout.Slot>();
      for (int i = 0; i < matrices.size(); i++) {
        var m = matrices.get(i);
        float[] scales = null;
        if (m.scaled) {
          scales = new float[m.columns];
          for (int j = 0; j < m.columns; j++) scales[j] = 1f / (1 + j % 5);
        }
        slots.add(
            new AxisLayout.Slot(
                m.name,
                places.get(i),
                m.rows,
                m.columns,
                m.offset < 0 ? -1 : starts[m.offset],
                scales));
      }
      var rates = new float[total];
      for (int i = 0; i < total; i++) rates[i] = 1e-3f * (1 + i % 3);
      for (int i = 0; i < slots.size(); i++) {
        var s = slots.get(i);
        Arrays.fill(rates, s.at(), s.at() + s.rows() * s.columns(), 1e-3f * (1 + i % 3));
      }
      var parameters = new FlatParameters(owner, normal(random, total, .05));
      var axes =
          new GradientAxes(
              owner, slots, rates, state -> new Checked(owner, kernels, parameters, state));
      int rows = 16;
      for (int time = 1; time <= 67; time++) {
        if (axes.measures()) write(normal(random, axes.measured.size(), .5), axes.measured);
        write(normal(random, total, rows * .1), parameters.gradients);
        axes.step(AdamStep.of(Examples.ADAM, rows, time, .7));
        if (time == 8 || time == 16 || time == 64) axes.refresh();
      }
      actor(owner, kernels, random);
    }
  }
}
