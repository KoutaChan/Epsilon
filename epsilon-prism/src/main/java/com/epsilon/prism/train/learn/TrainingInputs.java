package com.epsilon.prism.train.learn;

import ai.djl.ndarray.NDManager;
import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.runtime.PinnedUploads;
import com.epsilon.prism.Limits;
import com.epsilon.prism.input.BatchPlan;
import com.epsilon.prism.input.HostBatch;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.Tokenizer;
import com.epsilon.prism.model.InputTensors;
import com.epsilon.prism.train.compare.Comparison;
import com.epsilon.prism.train.compare.Finish;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Queue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.stream.IntStream;

/** 観測の書き出しと、GPU への転送。転送は更新のスレッドだけで行う。 */
final class TrainingInputs implements AutoCloseable {
  private static final int ENCODERS = 6;

  /** 順位の確率を手ごとに float へ丸めた時に許す、合計と 1 の差。 */
  private static final double RANK_SUM_TOLERANCE = 1e-5;

  /** GPU に載せた 1 束と、成績の集計に使う件数と重みの合計。 */
  record Batch(
      InputTensors input,
      EventGroups.Index events,
      HeadIndex index,
      int fresh,
      double finishWeight) {}

  private final InputFormat format;
  private final UpdateSettings update;
  private final double[] utilities;
  private final int[] classes;
  private final PinnedUploads uploads;

  /** 転送を終えたバッファ。足りなければ新しく作る。 */
  private final Queue<SelectedActions> free = new ConcurrentLinkedQueue<>();

  private final ExecutorService encoders = Executors.newFixedThreadPool(ENCODERS);
  private final ThreadLocal<Tokenizer> writers;
  private final ThreadLocal<Observation> views;

  TrainingInputs(NDManager owner, InputFormat format, UpdateSettings update, double[] utilities) {
    this.format = format;
    this.update = update;
    this.utilities = utilities;
    classes = Finish.of(format.variant()).classes();
    uploads = PinnedUploads.on(owner);
    writers = ThreadLocal.withInitial(() -> new Tokenizer(format));
    views = ThreadLocal.withInitial(() -> new Observation(format.variant()));
  }

  /** 1 本の 1 歩の入力が使う、ダイレクトバッファの大きさの上限（バイト）。 */
  static long bytes(InputFormat format, UpdateSettings update) {
    // 比べた手だけを詰め直す先も、元のバッファより大きくはならない。
    return 2L * update.parts() * BatchPlan.maxBytes(format, capacity(format, update));
  }

  private static BatchPlan.Capacity capacity(InputFormat format, UpdateSettings update) {
    int rows = update.partRows();
    return new BatchPlan.Capacity(
        rows,
        rows * format.maxEvents(),
        rows * Limits.MAX_TRANSITIONS,
        rows * Limits.MAX_LEGAL_ACTIONS);
  }

  /** 1 歩分の比較を、イベントの数の順に並べて束に分ける。どのスレッドから呼んでもよい。 */
  Step encode(List<Comparison> rows, boolean[] fresh, float[] weights, double finish) {
    if (rows.size() != update.rows()
        || fresh.length != rows.size()
        || weights.length != rows.size()
        || !Double.isFinite(finish)
        || finish < 0) {
      throw new IllegalArgumentException(
          "Expected "
              + update.rows()
              + " comparisons, got "
              + rows.size()
              + " rows, "
              + fresh.length
              + " flags, "
              + weights.length
              + " weights and finish="
              + finish);
    }
    var order =
        IntStream.range(0, rows.size())
            .boxed()
            .sorted(Comparator.comparingInt(i -> rows.get(i).events()))
            .toList();
    int count = update.parts();
    var parts = new ArrayList<Step.Part>(count);
    for (int k = 0; k < count; k++) {
      int from = (int) ((long) rows.size() * k / count);
      int to = (int) ((long) rows.size() * (k + 1) / count);
      parts.add(part(rows, fresh, weights, order.subList(from, to)));
    }
    return new Step(this, parts, finish);
  }

  private Step.Part part(
      List<Comparison> rows, boolean[] fresh, float[] weights, List<Integer> ids) {
    var chosen = ids.stream().map(rows::get).toList();
    var flags = new boolean[ids.size()];
    var scales = new float[ids.size()];
    int first = 0;
    for (int i = 0; i < ids.size(); i++) {
      int id = ids.get(i);
      flags[i] = fresh[id];
      scales[i] = weights[id];
      if (flags[i]) first++;
      check(chosen.get(i), scales[i], id);
    }
    var input = free.poll();
    if (input == null) {
      input = new SelectedActions(HostBatch.direct(format, capacity(format, update)));
    }
    write(chosen, input.host());
    var events = CompletableFuture.supplyAsync(input::groups, encoders);
    input.select(chosen);
    var targets = HeadIndex.Targets.of(format, input.rows(), flags, scales, utilities);
    var index = new HeadIndex(input.columns(), targets);
    double finishWeight = chosen.stream().mapToDouble(Comparison::multiplier).sum();
    return new Step.Part(input, events.join(), index, first, finishWeight);
  }

  private void check(Comparison row, float weight, int id) {
    if (row.ranks().length != format.seats() * row.actions().length
        || !(weight >= 0)
        || !(row.multiplier() >= 0)
        || !Float.isFinite(weight * row.multiplier())) {
      throw new IllegalArgumentException("Invalid targets or weights at comparison " + id);
    }
    long used = 0;
    for (int action : row.actions()) {
      if (action < 0 || action >= row.legal() || (used & (1L << action)) != 0) {
        throw new IllegalArgumentException("Invalid action " + action + " at comparison " + id);
      }
      used |= 1L << action;
    }
    for (int i = 0; i < row.finishes().length; i++) {
      int answer = row.finishes()[i];
      if (answer < 0 || answer >= classes[i % classes.length]) {
        throw new IllegalArgumentException("Invalid finish " + answer + " at comparison " + id);
      }
    }
    int seats = format.seats();
    for (int i = 0; i < row.actions().length; i++) {
      double sum = 0;
      for (int rank = 0; rank < seats; rank++) {
        float probability = row.ranks()[i * seats + rank];
        if (!(probability >= 0 && probability <= 1)) {
          throw new IllegalArgumentException(
              "Invalid rank probability at comparison " + id + ", action " + row.actions()[i]);
        }
        sum += probability;
      }
      if (Math.abs(sum - 1) > RANK_SUM_TOLERANCE) {
        throw new IllegalArgumentException(
            "Rank probabilities sum to "
                + sum
                + " at comparison "
                + id
                + ", action "
                + row.actions()[i]);
      }
    }
  }

  private void write(List<Comparison> rows, HostBatch host) {
    var plan = host.plan();
    plan.clear();
    var observation = new Observation(format.variant());
    for (int i = 0; i < rows.size(); i++) {
      var row = rows.get(i);
      observation.bind(row.observation(), 0);
      if (row.observation().length != observation.longs()
          || observation.legalActions() != row.legal()
          || plan.add(observation) != i) {
        throw new IllegalArgumentException("Invalid observation at row " + i);
      }
    }
    plan.seal();
    // 位置は確定しているので、別の行を同時に書ける。
    int tasks = Math.min(ENCODERS, rows.size());
    var pending = new CompletableFuture<?>[tasks];
    for (int part = 0; part < tasks; part++) {
      int from = rows.size() * part / tasks;
      int to = rows.size() * (part + 1) / tasks;
      pending[part] =
          CompletableFuture.runAsync(
              () -> {
                var writer = writers.get();
                var view = views.get();
                for (int i = from; i < to; i++) {
                  writer.write(view.bind(rows.get(i).observation(), 0), host, i);
                }
              },
              encoders);
    }
    CompletableFuture.allOf(pending).join();
  }

  List<Batch> send(NDManager target, Step step) {
    step.sent = true;
    var batches = new ArrayList<Batch>(step.parts.size());
    for (var part : step.parts) {
      var input = part.input().send(target);
      part.events().send(uploads, target);
      part.index().send(uploads, target);
      batches.add(
          new Batch(input, part.events().index(), part.index(), part.fresh(), part.finishWeight()));
      free.add(part.input());
    }
    return batches;
  }

  @Override
  public void close() {
    try (uploads;
        encoders) {
      // 入力の書き出しが終わってからバッファを閉じる。
    }
  }
}
