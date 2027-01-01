package com.epsilon.prism.train.learn;

import ai.djl.ndarray.NDManager;
import com.epsilon.prism.kernel.TrainingKernels;
import com.epsilon.prism.model.ModelHeader;
import com.epsilon.prism.model.PrismShape;
import java.io.DataInput;
import java.io.IOException;
import java.util.List;

/** 1 本のネットワーク。自分のストリームの中でだけ計算し、重みやモーメントをほかの本と共有しない。 */
final class NetworkUpdate {
  final TrainingState state;
  final Statistics statistics;
  private final NDManager owner;
  private final TrainingKernels kernels;
  private final KernelParameters measuring;
  private final KernelParameters ordinary;
  private final TrainingPass pass;
  private final ObjectiveSettings objective;
  private final UpdateSettings update;

  NetworkUpdate(
      NDManager owner,
      long stream,
      ModelHeader header,
      ObjectiveSettings objective,
      UpdateSettings update,
      Parameters parameters,
      Parameters.Weights initial) {
    this.owner = owner;
    this.objective = objective;
    this.update = update;
    var shape = (PrismShape.V4) header.shape();
    var format = header.format();
    kernels = new TrainingKernels(owner.getDevice().getDeviceId(), stream, format.seats());
    var flat = new FlatParameters(owner, initial.main());
    var slots = parameters.slots();
    var axes =
        new GradientAxes(
            owner,
            slots,
            parameters.rates(update.rates()),
            columns -> new GpuAxes(owner, kernels, flat, columns));
    state = new TrainingState(flat, axes, new ValueUpdate(owner, initial.value()));
    measuring =
        KernelParameters.of(
            shape, format, parameters, flat, slots, axes.measured, Addresses::device);
    ordinary = KernelParameters.of(shape, format, parameters, flat, slots, null, Addresses::device);
    flat.rearrange(kernels);
    pass = new TrainingPass(owner, kernels, shape, format);
    statistics = new Statistics(owner);
  }

  /** 入力の平均は 1 歩の最初の束でだけ測る。 */
  TrainingPass.Output add(
      NDManager scope,
      TrainingInputs.Batch batch,
      boolean measure,
      double finish,
      boolean cooling) {
    statistics.count(batch.index().rows, batch.fresh(), batch.finishWeight());
    var value = state.value().columns(measure ? batch.index().compared : 0);
    return pass.run(
        scope,
        batch,
        measure ? measuring : ordinary,
        objective,
        finish,
        cooling,
        value,
        statistics.sums);
  }

  void step(
      List<TrainingInputs.Batch> batches, double finish, long time, double scale, boolean cooling) {
    boolean measure = state.axes().measures();
    for (var batch : batches) {
      try (var scope = owner.newSubManager()) {
        add(scope, batch, measure, finish, cooling);
      }
      measure = false;
    }
    var adam = AdamStep.of(update.adam(), update.rows(), time, scale);
    state.axes().step(adam);
    state.flat().rearrange(kernels);
    // 初めは勾配の分布が速く変わるため、2 の冪の歩でも主軸を求め直す。
    if (time >= 8 && (time % update.adam().axes() == 0 || Long.bitCount(time) == 1)) {
      state.axes().refresh();
    }
    state.value().step(kernels, adam, update.rates().actor(), update.rates().bias());
    statistics.advance(time);
  }

  void restore(DataInput in, long steps) throws IOException {
    state.restore(in, steps);
    state.flat().rearrange(kernels);
    statistics.clear();
  }
}
