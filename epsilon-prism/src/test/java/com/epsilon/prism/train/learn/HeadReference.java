package com.epsilon.prism.train.learn;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Activation;
import ai.djl.nn.Parameter;
import ai.djl.nn.core.Linear;
import com.epsilon.prism.input.InputBlob.ActionColumn;
import com.epsilon.prism.input.InputBlob.Composition;
import com.epsilon.prism.input.InputBlob.RowColumn;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputSchema.ActionRole;
import com.epsilon.prism.model.HostColumns;
import com.epsilon.prism.model.InputTensors;
import com.epsilon.prism.model.TransitionNetwork;
import com.epsilon.prism.train.compare.Comparison;
import com.epsilon.prism.train.compare.Finish;
import java.util.List;
import java.util.Map;

/** 1 行ずつ DJL の式で組む、学習の頭と最大化する目的関数。頭の索引は使わず、手の表から直接読む。 */
final class HeadReference {
  private final NDManager owner;
  private final Map<String, Parameter> parameters;
  private final HostColumns columns;
  private final InputTensors input;
  private final TransitionNetwork.Output output;
  private final ObjectiveSettings settings;
  private final double[] utilities;
  private final int seats;
  private final List<ActionRole> kinds;
  private final DataType type;
  private final double epsilon;
  private final NDArray transitions;
  private final NDArray states;
  private final double flow;

  HeadReference(
      NDManager owner,
      TrainingModel model,
      HostColumns columns,
      InputTensors input,
      TransitionNetwork.Output output,
      ObjectiveSettings settings,
      double[] utilities,
      double epsilon,
      boolean cooling) {
    this.owner = owner;
    parameters = Parameters.named(model);
    this.columns = columns;
    this.input = input;
    this.output = output;
    this.settings = settings;
    this.utilities = utilities;
    seats = columns.format().seats();
    kinds = columns.format().roles().stream().filter(ActionRole::gate).toList();
    type = output.transitions().getDataType();
    this.epsilon = epsilon;
    transitions = cast(output.transitions(), DataType.FLOAT32);
    states = cast(output.states(), DataType.FLOAT32);
    flow = cooling ? settings.finishFade() : settings.finishFlow();
  }

  private static NDArray cast(NDArray array, DataType type) {
    return array.getDataType() == type
        ? array
        : array.getNDArrayInternal().differentiableCast(type);
  }

  private NDArray p(String name) {
    return parameters.get(name).getArray();
  }

  private NDArray linear(NDArray input, String name) {
    String bias = name.equals("placement.hidden") ? "placement.bias" : name + "Bias";
    var result = Linear.linear(cast(input, type), cast(p(name), type), cast(p(bias), type));
    return cast(result.singletonOrThrow(), DataType.FLOAT32);
  }

  private NDArray norm(NDArray x, String name) {
    return x.div(x.square().mean(new int[] {1}, true).add(epsilon).sqrt()).mul(p(name + ".norm"));
  }

  private NDArray state(int row) {
    return states.get(row).get("0:1");
  }

  private static NDArray rows(NDArray array, int first, int count) {
    return array.get(new NDIndex("{}:{}", first, first + count));
  }

  /** 混ぜる割合は定数として扱い、打つ価値と表現だけに勾配を流す。 */
  private NDArray shares(int first, int count) {
    return rows(output.values(), first, count)
        .stopGradient()
        .div(TransitionNetwork.TEMPERATURE)
        .softmax(0)
        .reshape(1, count);
  }

  private NDArray mixed(int first, int count) {
    return shares(first, count).matMul(rows(transitions, first, count));
  }

  private int start(int action) {
    return columns.action(action, ActionColumn.FIRST_TRANSITION);
  }

  private int count(int action) {
    return columns.action(action, ActionColumn.TRANSITIONS);
  }

  private ActionRole role(int action) {
    return columns.format().roles().get(columns.action(action, ActionColumn.ROLE));
  }

  private NDArray discard(int action) {
    var x = norm(rows(transitions, start(action), 1), "discardValue");
    var hidden = Activation.swish(linear(x, "discardValue.hidden"), 1f);
    var exact = rows(input.get(Tensor.DISCARD_EXACT), start(action), 1);
    var direct = hidden.matMul(p("discardValue.output")).add(exact.matMul(p("discardValue.exact")));
    var residual =
        hidden
            .matMul(p("discardValue.residual"))
            .add(exact.matMul(p("discardValue.residualExact")));
    return direct.reshape(1, 1).concat(residual.get(":, :2"), 1);
  }

  private NDArray gate(int row, int action, NDArray base) {
    int kind = kinds.indexOf(role(action));
    var hand = mixed(start(action), count(action));
    var x = norm(hand, "gates").concat(norm(base, "gates"), 1).concat(state(row), 1);
    var exact = rows(input.get(Tensor.ACTION_EXACT), action, 1);
    var u =
        linear(x, "gates.hidden")
            .add(p("gates.kindOffset").get(kind))
            .add(exact.matMul(p("gates.exactProjection").get(kind).transpose()));
    var hidden = Activation.swish(u, 1f);
    var direct =
        hidden
            .matMul(p("gates.output").get(kind))
            .add(exact.matMul(p("gates.exactOutput").get(kind)))
            .add(p("gates.outputBias").get(kind));
    var residual =
        hidden
            .matMul(p("gates.residual").reshape(kinds.size(), seats - 1, -1).get(kind).transpose())
            .add(exact.matMul(p("gates.residualExact").get(kind).transpose()))
            .add(p("gates.residualBias").get(kind));
    return direct.reshape(1, 1).concat(residual.get(":, :2"), 1);
  }

  /** 立直は同じ打牌、手番のゲートは第 1 軸が最大の打牌か立直が基準になる。 */
  private NDArray coordinates(int row, int first, int legal) {
    var axes = new NDArray[legal];
    int begin = -1;
    int discards = 0;
    for (int i = 0; i < legal; i++) {
      int action = first + i;
      if (role(action).composition() == Composition.DISCARD_VALUE) {
        axes[i] = discard(action);
        if (begin < 0) begin = start(action);
        discards++;
      }
    }
    NDArray pivot = null;
    float best = Float.NEGATIVE_INFINITY;
    for (int i = 0; i < legal; i++) {
      int action = first + i;
      switch (role(action).composition()) {
        case ZERO -> axes[i] = owner.zeros(new Shape(1, 3));
        case DISCARD_VALUE -> {}
        case TURN_GATE -> {
          axes[i] = gate(row, action, mixed(begin, discards));
          continue;
        }
        case RIICHI_GATE, RESPONSE_GATE -> {
          int base = columns.action(action, ActionColumn.BASE);
          axes[i] = gate(row, action, mixed(start(base), 1));
          if (role(action).composition() == Composition.RIICHI_GATE) {
            axes[i] = axes[i].add(axes[base - first]);
          }
        }
      }
      if (role(action).composition() == Composition.DISCARD_VALUE
          || role(action).composition() == Composition.RIICHI_GATE) {
        float score = axes[i].getFloat(0, 0);
        if (score > best) {
          best = score;
          pivot = axes[i];
        }
      }
    }
    for (int i = 0; i < legal; i++) {
      if (role(first + i).composition() == Composition.TURN_GATE) axes[i] = axes[i].add(pivot);
    }
    var matrix = NDArrays.concat(new NDList(axes));
    return matrix.sub(matrix.mean(new int[] {0}, true));
  }

  private NDArray ranks(int row, NDArray axes) {
    var leading = states.get(row).get(new NDIndex(":{}", seats + 1)).reshape(1, -1);
    var units = Activation.swish(linear(leading, "placement.hidden"), 1f);
    var coefficients =
        units
            .matMul(p("placement.projection").transpose())
            .add(p("placement.offset"))
            .reshape(4, seats)
            .add(owner.create(TrainingModel.coefficients(seats), new Shape(4, seats)));
    return axes.matMul(coefficients.get("1:")).add(coefficients.get(0)).logSoftmax(1);
  }

  private NDArray passed(NDArray x) {
    return x.mul(flow).add(x.stopGradient().mul(1 - flow));
  }

  private NDArray finish(int row, int action, Comparison comparison, int i) {
    var hand = norm(passed(mixed(start(action), count(action))), "finish");
    var logits = linear(hand.concat(passed(state(row)), 1), "finish.own").reshape(-1);
    var classes = Finish.of(columns.format().variant()).classes();
    int start = 0;
    var terms = new NDList();
    for (int q = 0; q < classes.length; q++) {
      int answer = comparison.finishes()[i * classes.length + q];
      terms.add(rows(logits, start, classes[q]).logSoftmax(0).get(answer).reshape(1));
      start += classes[q];
    }
    return NDArrays.concat(terms).sum();
  }

  /** 期待効用に温度を掛けたエントロピーを足し、中心化した二乗誤差を引く。 */
  private NDArray value(NDArray chosen, float[] targets) {
    var residual = owner.create(targets).sub(chosen);
    var log = chosen.div(settings.temperature()).logSoftmax(0);
    var entropy = log.mul(log.exp()).sum().neg().sub(Math.log(targets.length));
    var reward = owner.create(targets).mul(log.exp()).sum();
    var penalty = residual.sub(residual.mean()).square().mean().mul(.5 * settings.center());
    return reward.add(entropy.mul(settings.temperature())).sub(penalty);
  }

  NDArray objective(List<Comparison> rows, float[] weights, double finish) {
    var terms = new NDList();
    for (int row = 0; row < rows.size(); row++) {
      var comparison = rows.get(row);
      int first = columns.row(row, RowColumn.FIRST_ACTION);
      int legal = columns.row(row, RowColumn.ACTIONS);
      var log = ranks(row, coordinates(row, first, legal));
      int n = comparison.actions().length;
      var chosen = new NDList();
      var targets = new float[n];
      var likelihood = new NDList();
      for (int i = 0; i < n; i++) {
        int a = first + comparison.actions()[i];
        targets[i] = (float) comparison.utility(i, utilities);
        var values = rows(output.values(), start(a), count(a));
        chosen.add(shares(start(a), count(a)).matMul(values).reshape(1));
        var target = rows(owner.create(comparison.ranks()), i * seats, seats);
        var rank = log.get(a - first).mul(target).sum().mul(settings.ranks());
        likelihood.add(rank.add(finish(row, a, comparison, i).mul(finish)).reshape(1));
      }
      var score = value(NDArrays.concat(chosen), targets).mul(weights[row]);
      var term = score.add(NDArrays.concat(likelihood).sum().div(n)).mul(comparison.multiplier());
      terms.add(term.reshape(1));
    }
    return NDArrays.concat(terms).sum();
  }
}
