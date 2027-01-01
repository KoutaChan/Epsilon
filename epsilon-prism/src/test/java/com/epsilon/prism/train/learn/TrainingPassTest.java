package com.epsilon.prism.train.learn;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;

import ai.djl.Device;
import ai.djl.ndarray.types.DataType;
import ai.djl.pytorch.engine.PtEngine;
import com.epsilon.base.torch.Torch;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.model.SmallModel;
import com.epsilon.prism.train.learn.GradientReference.Pivot;
import java.util.ArrayList;
import java.util.List;
import org.testng.annotations.Test;

/** 表現と価値は順伝播で、勾配は全ての層について CPU の自動微分と照合する。 */
public class TrainingPassTest {
  @Test(groups = "gpu", dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void kernelsMatchTheNetworkAndItsDerivative(Variant variant) {
    for (boolean cooling : new boolean[] {false, true}) {
      compare(variant, cooling, Pivot.NORMAL);
    }
  }

  /** 同点の打牌・立直のうち先頭の手を選んで微分する CPU の計算と照合する。 */
  @Test(groups = "gpu", dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void tiedTurnGatesReturnGradientsToTheFirstMaximum(Variant variant) {
    for (var pivot : List.of(Pivot.DISCARDS, Pivot.BOTH, Pivot.RIICHI)) {
      compare(variant, false, pivot);
    }
  }

  private static void compare(Variant variant, boolean cooling, Pivot pivot) {
    var shape = SmallModel.published(1);
    var layout = new Parameters(shape, shape.format(variant));
    var full = GradientReference.of(variant, DataType.FLOAT32, cooling, pivot);
    var rounded = GradientReference.of(variant, DataType.BFLOAT16, cooling, pivot);
    var gpu = actual(layout, variant, cooling, pivot);
    forward("states", full.states(), rounded.states(), gpu.states());
    forward("transitions", full.transitions(), rounded.transitions(), gpu.transitions());
    forward("values", full.values(), rounded.values(), gpu.values());
    assertEquals(gpu.objective(), rounded.objective(), .005 * Math.abs(rounded.objective()));
    var exact = full.gradients();
    var near = rounded.gradients();
    var got = gpu.gradients();
    var wrong = new ArrayList<String>();
    for (var tensor : layout.tensors()) {
      gradient(
          tensor.name(),
          exact.main(),
          near.main(),
          got.main(),
          tensor.start(),
          tensor.size(),
          wrong);
    }
    gradient("value", exact.value(), near.value(), got.value(), 0, ValueLayout.SIZE, wrong);
    assertEquals(String.join("\n", wrong), "", pivot.name());
  }

  /** 同じ 8 局面を 1 束、2 束、4 束に分ける。軸の測定は行わず、Adam に渡す直前の勾配を比べる。 */
  @Test(groups = "gpu", dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void splittingTheBatchPreservesAccumulatedGradients(Variant variant) {
    var shape = SmallModel.published(1);
    var header = new SmallModel(variant, shape).header();
    var layout = new Parameters(shape, header.format());
    var initial = initial(layout, variant, Pivot.NORMAL);
    var rows = Examples.gradientRows(variant).subList(0, 8);
    var settings = Examples.OBJECTIVE;
    var weights = GradientReference.weights(rows.size());
    try (var device = Torch.manager(Device.gpu(0));
        var stream = ((PtEngine) device.getEngine()).newStream(device.getDevice());
        var ignored = stream.openScope()) {
      Parameters.Weights whole = null;
      for (int parts : new int[] {1, 2, 4}) {
        var update = Examples.update(rows.size(), rows.size() / parts, 1);
        try (var owner = device.newSubManager();
            var source =
                new TrainingInputs(owner, header.format(), update, header.reward().utilities())) {
          var network =
              new NetworkUpdate(owner, stream.getId(), header, settings, update, layout, initial);
          var step = source.encode(rows, new boolean[rows.size()], weights, settings.finish());
          var batches = source.send(owner, step);
          assertEquals(batches.size(), parts);
          for (var batch : batches) {
            try (var scope = owner.newSubManager()) {
              network.add(scope, batch, false, settings.finish(), false);
            }
          }
          var actual = gradients(network);
          if (whole == null) {
            whole = actual;
            continue;
          }
          // 束を分けると加算順が変わるので、テンソルごとの相対 RMS で比べる。
          for (var tensor : layout.tensors()) {
            double diff = error(whole.main(), actual.main(), tensor.start(), tensor.size());
            assertTrue(diff < .01, parts + " batches, " + tensor.name() + " error=" + diff);
          }
          double diff = error(whole.value(), actual.value(), 0, ValueLayout.SIZE);
          assertTrue(diff < .01, parts + " batches, value error=" + diff);
        }
      }
    }
  }

  private static Parameters.Weights initial(Parameters layout, Variant variant, Pivot pivot) {
    try (var cpu = Torch.cpu()) {
      var model = GradientReference.model(cpu, variant, pivot);
      return layout.pack(model, p -> p.getArray().toFloatArray());
    }
  }

  private static Parameters.Weights gradients(NetworkUpdate network) {
    return new Parameters.Weights(
        network.state.flat().gradients.toFloatArray(),
        network.state.value().columns(0).gradient().toFloatArray());
  }

  private static GradientReference actual(
      Parameters layout, Variant variant, boolean cooling, Pivot pivot) {
    var header = new SmallModel(variant, SmallModel.published(1)).header();
    var rows = Examples.gradientRows(variant);
    var update = Examples.update(rows.size(), rows.size(), 1);
    var settings = Examples.OBJECTIVE;
    var initial = initial(layout, variant, pivot);
    try (var device = Torch.manager(Device.gpu(0));
        var stream = ((PtEngine) device.getEngine()).newStream(device.getDevice());
        var ignored = stream.openScope();
        var source =
            new TrainingInputs(device, header.format(), update, header.reward().utilities())) {
      var network =
          new NetworkUpdate(device, stream.getId(), header, settings, update, layout, initial);
      var step =
          source.encode(
              rows,
              new boolean[rows.size()],
              GradientReference.weights(rows.size()),
              settings.finish());
      var batch = source.send(device, step).getFirst();
      var output = network.add(device, batch, false, settings.finish(), cooling);
      // 頭は個々の価値を返さない。表現と 1 列の重みから読み直した値と、頭が実際に計算した目的関数の両方を比べる。
      var values =
          ActorLayer.values(
              device.create(initial.value()), output.transitions().toType(DataType.FLOAT32, false));
      var sums = network.statistics.sums.get(1).toFloatArray();
      double objective =
          GradientReference.WEIGHT * sums[0]
              - settings.ranks() * sums[1]
              + settings.finish() * (sums[3] + sums[4] + sums[5]);
      return new GradientReference(
          GradientReference.full(output.states()),
          GradientReference.full(output.transitions()),
          values.toFloatArray(),
          objective,
          gradients(network));
    }
  }

  private static void forward(String name, float[] full, float[] rounded, float[] gpu) {
    assertEquals(gpu.length, full.length, name);
    assertEquals(gpu.length, rounded.length, name);
    for (var reference : new float[][] {full, rounded}) {
      double error = error(reference, gpu, 0, gpu.length);
      assertTrue(error < .02, name + " relative error=" + error);
    }
  }

  /**
   * FP32 の勾配からのずれが大きすぎるテンソルを wrong に足す。ずれの線は、CPU で BF16 に丸めた時のずれの 2 倍か、ReLU の折れ目を丸めでまたいだ時の
   * 飛びより大きい .1。
   */
  private static void gradient(
      String name,
      float[] full,
      float[] rounded,
      float[] gpu,
      int start,
      int length,
      List<String> wrong) {
    double rounding = error(full, rounded, start, length);
    double actual = error(full, gpu, start, length);
    if (!(actual <= Math.max(.1, 2 * rounding))) {
      wrong.add(name + " error=" + actual + ", rounding=" + rounding);
    }
  }

  private static double error(float[] a, float[] b, int start, int length) {
    double square = 0;
    double difference = 0;
    for (int i = start; i < start + length; i++) {
      double d = a[i] - (double) b[i];
      square += (double) a[i] * a[i];
      difference += d * d;
    }
    return Math.sqrt(difference / Math.max(square, 1e-14));
  }
}
