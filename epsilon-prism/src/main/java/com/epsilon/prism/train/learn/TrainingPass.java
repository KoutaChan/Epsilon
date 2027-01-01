package com.epsilon.prism.train.learn;

import static com.epsilon.prism.kernel.TrainingKernels.Element.BFLOAT16;
import static com.epsilon.prism.kernel.TrainingKernels.Element.FLOAT32;
import static com.epsilon.prism.kernel.TrainingKernels.Element.UINT8;
import static com.epsilon.prism.train.learn.Addresses.device;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.kernel.TrainingKernels;
import com.epsilon.prism.model.EncoderLayer;
import com.epsilon.prism.model.PrismShape;
import com.epsilon.prism.model.TokenType;

/** 1 束の順伝播と逆伝播。勾配は 1 歩分の列に足す。 */
final class TrainingPass {
  private static final float SCALE = (float) EncoderLayer.SCALE;
  private static final int HIDDEN = PrismShape.V4.HIDDEN;

  /** 逆伝播の前に学習の頭が読む、固定トークンの状態と遷移の表現。 */
  record Output(NDArray states, NDArray transitions) {}

  /** 束ごとに少しずつ違う大きさの配列を、同じ大きさで確保して再利用しやすくする。 */
  private static final class Room {
    private long bytes;

    NDArray take(NDManager manager, long needed) {
      if (needed > bytes) bytes = needed + needed / 16;
      return manager.create(new Shape(bytes), DataType.UINT8);
    }
  }

  private final TrainingKernels kernels;
  private final KernelShapes shapes;
  private final KernelInputs inputs;
  private final Room trunkValues = new Room();
  private final Room trunkWork = new Room();
  private final Room transitionValues = new Room();
  private final Room transitionWork = new Room();
  private final Room headWork = new Room();

  TrainingPass(NDManager owner, TrainingKernels kernels, PrismShape.V4 shape, InputFormat format) {
    this.kernels = kernels;
    var sets = BoardSets.of(format.tileTokens());
    shapes = new KernelShapes(shape, format, sets);
    inputs = new KernelInputs(owner, format, sets, Addresses::device);
  }

  Output run(
      NDManager scope,
      TrainingInputs.Batch batch,
      KernelParameters weights,
      ObjectiveSettings objective,
      double finish,
      boolean cooling,
      ValueUpdate.Columns value,
      NDArray sums) {
    var input = batch.input();
    var format = input.format();
    var index = batch.index();
    var river = new Shape(input.rows(), format.tiles(), shapes.riverRow);
    var cells = scope.create(river, DataType.BFLOAT16);
    var gradCells = scope.create(river, DataType.BFLOAT16);
    var states =
        scope.create(new Shape(index.rows, format.fixedTokens(), HIDDEN), DataType.BFLOAT16);
    var transitions = scope.create(new Shape(index.transitions, HIDDEN), DataType.BFLOAT16);
    var trunkShape = shapes.trunk(batch);
    var tokens = inputs.trunk(batch, cells, gradCells);
    var trunk = kernels.trunkMemory(trunkShape);
    var saved = trunkValues.take(scope, trunk.saved());
    kernels.trunkForward(
        trunkShape,
        shapes.epsilon,
        SCALE,
        weights.trunk(),
        tokens,
        device(saved, UINT8),
        device(states, BFLOAT16));

    var transitionShape = shapes.transitions(index);
    var moves = inputs.transitions(input, states, cells, gradCells);
    var layer = kernels.transitionMemory(transitionShape);
    var hidden = transitionValues.take(scope, layer.saved());
    kernels.transitionForward(
        transitionShape,
        shapes.epsilon,
        SCALE,
        weights.transitions(),
        moves,
        device(hidden, UINT8),
        device(transitions, BFLOAT16));

    var gradTransitions = scope.create(transitions.getShape(), DataType.BFLOAT16);
    var leading =
        scope.create(new Shape(index.rows, TokenType.TILE.first(format), HIDDEN), DataType.FLOAT32);
    var outputs =
        new long[] {
          device(gradTransitions, BFLOAT16),
          device(leading, FLOAT32),
          device(value.gradient(), FLOAT32),
          device(value.centers(), FLOAT32),
          device(sums, FLOAT32)
        };
    var headShape = shapes.heads(index);
    try (var work = headWork.take(scope, kernels.valueHeadsMemory(headShape))) {
      kernels.valueHeads(
          headShape,
          shapes.epsilon,
          shapes.objective(objective, finish, cooling),
          weights.heads(),
          inputs.heads(batch, states, transitions, value.weights()),
          device(work, UINT8),
          outputs);
    }

    var gradStates = scope.create(states.getShape(), DataType.BFLOAT16);
    try (var work = transitionWork.take(scope, layer.scratch())) {
      kernels.transitionBackward(
          transitionShape,
          shapes.epsilon,
          SCALE,
          weights.transitions(),
          moves,
          device(hidden, UINT8),
          device(work, UINT8),
          device(gradTransitions, BFLOAT16),
          device(leading, FLOAT32),
          device(gradStates, BFLOAT16));
    }
    try (var work = trunkWork.take(scope, trunk.scratch())) {
      kernels.trunkBackward(
          trunkShape,
          shapes.epsilon,
          SCALE,
          weights.trunk(),
          tokens,
          device(saved, UINT8),
          device(work, UINT8),
          device(gradStates, BFLOAT16));
    }
    return new Output(states, transitions);
  }
}
