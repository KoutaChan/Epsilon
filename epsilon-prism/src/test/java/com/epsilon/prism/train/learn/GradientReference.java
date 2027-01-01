package com.epsilon.prism.train.learn;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import com.epsilon.base.torch.Torch;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.InputSchema.ActionRole;
import com.epsilon.prism.model.Context;
import com.epsilon.prism.model.NetworkInputs;
import com.epsilon.prism.model.SmallModel;
import com.epsilon.prism.model.Staging;
import java.util.Arrays;
import java.util.SplittableRandom;

/** 配布用の 1 本を通し、全てのパラメーターの勾配を CPU の自動微分で求める。 */
record GradientReference(
    float[] states,
    float[] transitions,
    float[] values,
    double objective,
    Parameters.Weights gradients) {

  /** 手番の基準を選ぶ第 1 軸だけを同点にし、勾配の戻り先を第 2・第 3 軸で区別する。 */
  enum Pivot {
    NORMAL,
    DISCARDS,
    BOTH,
    RIICHI;

    void adjust(InputFormat format, String name, float[] values) {
      if (this == NORMAL) return;
      switch (name) {
        case "discardValue.output", "discardValue.exact" -> Arrays.fill(values, 0);
        case "gates.output", "gates.exactOutput", "gates.outputBias" -> {
          var gates = format.roles().stream().filter(ActionRole::gate).toList();
          int width = values.length / gates.size();
          int first = gates.indexOf(ActionRole.RIICHI) * width;
          Arrays.fill(values, first, first + width, 0);
          if (name.equals("gates.outputBias")) {
            values[first] = this == DISCARDS ? -1 : this == RIICHI ? 1 : 0;
          }
        }
      }
    }
  }

  /** 出口が 0 の層にも勾配を流す。打つ価値は遷移を混ぜる温度と同じ程度にする。 */
  static TrainingModel model(NDManager owner, Variant variant, Pivot pivot) {
    var shape = SmallModel.published(1);
    var format = shape.format(variant);
    var model = new TrainingModel(shape, format);
    model.initialize(owner, 31);
    var random = new SplittableRandom(53);
    Parameters.named(model)
        .forEach(
            (name, parameter) -> {
              var array = parameter.getArray();
              var values = array.toFloatArray();
              boolean readout = name.equals("value.direct") || name.equals("value.output");
              for (int i = 0; i < values.length; i++) {
                values[i] += (float) (.005 * random.nextGaussian());
                if (readout) values[i] *= .02f;
              }
              pivot.adjust(format, name, values);
              array.set(values);
              array.setRequiresGradient(true);
            });
    return model;
  }

  static final float WEIGHT = .8f;

  static float[] weights(int size) {
    float[] weights = new float[size];
    Arrays.fill(weights, WEIGHT);
    return weights;
  }

  static GradientReference of(Variant variant, DataType type, boolean cooling) {
    return of(variant, type, cooling, Pivot.NORMAL);
  }

  static GradientReference of(Variant variant, DataType type, boolean cooling, Pivot pivot) {
    var shape = SmallModel.published(1);
    var header = new SmallModel(variant, shape).header();
    var parameters = new Parameters(shape, header.format());
    var rows = Examples.gradientRows(variant);
    var update = Examples.update(rows.size(), rows.size(), 1);
    var utilities = header.reward().utilities();
    var settings = Examples.OBJECTIVE;
    var weights = weights(rows.size());
    try (var cpu = Torch.cpu();
        var inputs = new TrainingInputs(cpu, header.format(), update, utilities)) {
      var model = model(cpu, variant, pivot);
      var step = inputs.encode(rows, new boolean[rows.size()], weights, settings.finish());
      var input = step.parts.getFirst().input();
      var staging = new Staging();
      var columns = input.columns();
      var batch = NetworkInputs.stage(input.send(cpu), columns, staging);
      staging.send(cpu);
      try (var collector = cpu.getEngine().newGradientCollector()) {
        var output = model.network.evaluate(new Context(cpu, type, true), batch);
        var heads =
            new HeadReference(
                cpu,
                model,
                columns,
                batch.tensors(),
                output,
                settings,
                utilities,
                shape.epsilon(),
                cooling);
        var objective = heads.objective(input.rows(), weights, settings.finish());
        collector.backward(objective);
        var gradients =
            parameters.pack(
                model,
                parameter -> {
                  NDArray array = parameter.getArray();
                  if (!array.hasGradient())
                    throw new AssertionError(parameter.getName() + " missing gradient");
                  try (var grad = array.getGradient()) {
                    return grad.toFloatArray();
                  }
                });
        return new GradientReference(
            full(output.states()),
            full(output.transitions()),
            output.values().toFloatArray(),
            objective.getFloat(),
            gradients);
      }
    }
  }

  static float[] full(NDArray array) {
    return array.toType(DataType.FLOAT32, false).toFloatArray();
  }
}
