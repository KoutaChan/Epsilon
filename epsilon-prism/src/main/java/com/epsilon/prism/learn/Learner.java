package com.epsilon.prism.learn;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Parameter;
import ai.djl.pytorch.engine.PtEngine;
import ai.djl.pytorch.engine.PtFlatGradientPacker;
import ai.djl.pytorch.engine.PtStream;
import ai.djl.training.GradientCollector;
import ai.djl.training.ParameterStore;
import ai.djl.training.optimizer.Optimizer;
import com.epsilon.agent.learn.DataParallelGroup;
import com.epsilon.agent.learn.DataParallelGroup.Update;
import com.epsilon.agent.runtime.NetworkDevices;
import com.epsilon.agent.runtime.NetworkRuntime;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.prism.backend.KernelDevices;
import com.epsilon.prism.input.BatchPlan;
import com.epsilon.prism.kernel.KernelProvider;
import com.epsilon.prism.kernel.KernelProviders;
import com.epsilon.prism.kernel.TrainingKernels;
import com.epsilon.prism.model.AttentionTape;
import com.epsilon.prism.model.LearningRateSchedule;
import com.epsilon.prism.model.Outputs;
import com.epsilon.prism.model.PairLoss;
import com.epsilon.prism.model.Pass;
import com.epsilon.prism.model.PrismLoss;
import com.epsilon.prism.model.PrismNetwork;
import com.epsilon.prism.model.PrismShape;
import com.epsilon.prism.model.StagedBatch;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.LongAdder;

/**
 * 1 回の学習で使う学習器。デバイスごとのレーンでマイクロバッチの順伝播と逆伝播を行い、勾配を集めて AdamW（重みの
 * 減衰 0、FP32 の連続バッファ）で 1 ステップ進める。レーン 0 がマスターのネットワークで、残りはデータ並列のレプリカ。GPU のレーンは BF16、
 * CPU のレーンは FP32 で計算する。GPU の学習演算は各レーンの計算ストリームで、対応するプロバイダーに委ねる。
 *
 * <p>1 ステップの損失は、マイクロバッチごとの {@link PrismLoss#total} の和である。差分整合の分母 B_C は、1 ステップの全てのレーンを通して
 * 数える。補助の項には、元のバッチの行が占める割合（{@link Microbatch#share}）とゲイン K′ を掛ける（replay では K′ = 1）。勾配のノルムは
 * 上限でクリップし、クリップしたステップ数を見積もる。
 *
 * <p>教師（アンカーの s を混ぜたもの。{@link Teacher}）は、マイクロバッチを作るときにできている。ネットワークの入力・インデックス・損失の
 * 入力（教師を含む）は、{@link StepFeed} がページ固定の領域に前もって並べておく（{@link StagedBatch}）。レーンは、型ごとに 1 回の非同期の
 * 転送をレーンの転送用のストリームに積むだけである（{@link Microbatch#send}）。マイクロバッチ i の計算を積む前に i+1 の転送を積む。
 * 計算ストリームは i の順伝播の直前に i の転送が終わるのだけを待つ（{@link StagedBatch.Upload#receive}）ので、i+1 の転送は i の計算と
 * 重なる。ホストは転送もインデックスの組み立ても待たずに、順伝播・損失・逆伝播を積み続ける。
 *
 * <p>ウォームアップ（{@link #rehearse}）では、最初のステップの前にレーンとレプリカを作り、各レーンでマイクロバッチを 1 つ通して、カーネルと
 * 作業領域を用意する。
 *
 * <p>学習カーネルは学習器を作るときにデバイスごとに開き、レーンを作り終えたらそのレーンに渡す。レーンに渡すまでは学習器が持ち、途中で
 * 失敗したときや閉じるときに閉じる。レーンが持つイベントと学習カーネルは、レーンを閉じるときに閉じる。
 */
final class Learner implements AutoCloseable {

  /** GPU で損失をホストへ読み戻すステップの間隔。同期を減らすためで、報告する損失は読み戻したステップの値で代表させる。 */
  static final int METRIC_EVERY = 20;

  private final Model canonical;
  private final PrismNetwork network;
  private final NetworkDevices devices;
  private final LearningRateSchedule schedule;
  private final float gradientClip;
  private final PrismLoss loss;
  private final PairLoss pair;
  private final Optimizer optimizer;

  /** 補助のヘッドの項に掛けるゲイン K′（{@link Teacher#gain}）。 */
  private final float gain;

  /** デバイスごとの学習カーネル（無ければ null）。レーンに渡したものは null にする。 */
  private final TrainingKernels[] kernels;

  /** レーンごとに、順伝播を Attention の記録（{@link AttentionTape}）で行うか。 */
  private final boolean[] attentionTapes;

  /**
   * レーンの計算用と転送用のストリームを借りるランタイム。所有者は呼び出し元で、学習器は閉じない。系譜では反復をまたいで同じものを渡す。
   * PyTorch のキャッシュはストリームごとなので、反復ごとに別のストリームになると、前の反復の作業領域のキャッシュが使い回されずに残るからである。
   */
  private final NetworkRuntime runtime;

  private final LongAdder transferNanos = new LongAdder();
  private final LongAdder computeNanos = new LongAdder();
  private final LongAdder optimizerNanos = new LongAdder();
  private ParallelOptimizer parallel;

  /** レーンを作るのに失敗したときの例外。学習カーネルはレーンと一緒に閉じたので、作り直さない。 */
  private Throwable laneFailure;

  private boolean pendingUpdates;
  private int step;

  /** 今の更新の学習率（{@link #train} が決め、AdamW の更新の中で読む）。 */
  private volatile float rate;

  static boolean samplesLoss(int optimizerStep, boolean gpu) {
    return !gpu || optimizerStep % METRIC_EVERY == 1;
  }

  boolean sampledLoss() {
    return samplesLoss(step, devices.primary().isGpu());
  }

  /** レーンのデバイスで学習カーネルを開く。開けるカーネルが無ければ null を返し、レーンは DJL の演算を使う。 */
  @FunctionalInterface
  interface LaneKernels {
    TrainingKernels open(Device device, PrismNetwork network, PtStream stream);
  }

  /**
   * 学習器を作る。GPU のデバイスでは、対応するプロバイダーの学習カーネルを開く（{@link #training}）。
   *
   * @param canonical マスターのネットワークのモデル（ブロックは {@link PrismNetwork}、デバイスは学習に使うデバイスの先頭）
   * @param devices 学習に使うデバイス（先頭がマスター）
   * @param plan 学習の計画
   * @param gain 補助のヘッドの項に掛けるゲイン K′（{@link Teacher#gain}）
   * @param runtime ストリームを借りるランタイム（閉じるのは呼び出し元）
   */
  Learner(
      Model canonical, NetworkDevices devices, FitPlan plan, float gain, NetworkRuntime runtime) {
    this(canonical, devices, plan, gain, runtime, Learner::training);
  }

  /**
   * 学習カーネルの開き方を選んで学習器を作る。デバイスごとに学習カーネルを開き、途中で失敗したら開いたものを閉じてから投げ直す。
   *
   * @param canonical マスターのネットワークのモデル
   * @param devices 学習に使うデバイス（先頭がマスター）
   * @param plan 学習の計画
   * @param gain 補助のヘッドの項に掛けるゲイン K′
   * @param runtime ストリームを借りるランタイム（閉じるのは呼び出し元）
   * @param laneKernels デバイスごとに学習カーネルを開く方法（GPU のデバイスには計算ストリームを、CPU には null を渡す）
   */
  Learner(
      Model canonical,
      NetworkDevices devices,
      FitPlan plan,
      float gain,
      NetworkRuntime runtime,
      LaneKernels laneKernels) {
    if (!(canonical.getBlock() instanceof PrismNetwork block)) {
      throw new IllegalArgumentException("the model does not hold a PRISM network");
    }
    if (!canonical.getNDManager().getDevice().equals(devices.primary())) {
      throw new IllegalArgumentException("the model is not on the primary learner device");
    }
    this.canonical = canonical;
    this.network = block;
    this.devices = devices;
    schedule = plan.schedule();
    gradientClip = plan.learner().gradientClip();
    loss =
        new PrismLoss(
            plan.auxiliary(), plan.learner().rowAnchor(), plan.learner().rowAnchorDiscards());
    pair = PairLoss.objective(plan.learner().classWeight());
    this.gain = gain;
    this.runtime = runtime;
    kernels = new TrainingKernels[devices.size()];
    attentionTapes = new boolean[devices.size()];
    try {
      for (int lane = 0; lane < kernels.length; lane++) {
        Device device = devices.get(lane);
        PtStream stream = device.isGpu() ? runtime.streams(device).compute() : null;
        kernels[lane] = laneKernels.open(device, block, stream);
        attentionTapes[lane] = kernels[lane] != null;
      }
      optimizer = plan.learner().adamEpsilon().optimizer(t -> rate, gain);
    } catch (RuntimeException | Error failure) {
      closeKernels(failure);
      throw failure;
    }
  }

  /**
   * レーンごとに、順伝播を Attention の記録で行うかを返す。マイクロバッチを並べる側（{@link StepFeed}）が、レーンの順伝播が読む
   * インデックスだけを作るのに使う。
   *
   * @return レーンの順の真偽（写し）
   */
  boolean[] attentionTapes() {
    return attentionTapes.clone();
  }

  /**
   * 1 ステップ分のマイクロバッチで 1 回更新する。
   *
   * @param prepared 1 ステップ分のマイクロバッチ
   * @return 更新の前の損失（読み戻さないステップは NaN）
   */
  double train(StepFeed.Step prepared) {
    rate = (float) schedule.rate(++step);
    ParallelOptimizer group = parallel();
    List<Integer> active = new ArrayList<>();
    List<DataParallelGroup.LaneWork<NetworkLane, Double>> work = new ArrayList<>();
    for (int lane = 0; lane < prepared.lanes().size(); lane++) {
      List<Microbatch> parts = prepared.lanes().get(lane);
      if (parts.isEmpty()) {
        continue;
      }
      active.add(lane);
      work.add(worker -> backward(worker, parts, prepared));
    }
    int[] lanes = active.stream().mapToInt(Integer::intValue).toArray();
    try {
      long started = System.nanoTime();
      double value = group.execute(lanes, work).stream().mapToDouble(Double::doubleValue).sum();
      long computed = System.nanoTime();
      group.step(lanes, List.of(new Update(ParameterSet.ALL, optimizer, 1f)));
      long updated = System.nanoTime();
      computeNanos.add(computed - started);
      optimizerNanos.add(updated - computed);
      pendingUpdates = true;
      return value;
    } catch (IOException failure) {
      clearFailedStep(group, failure);
      throw new UncheckedIOException("PRISM learner execution failed", failure);
    } catch (RuntimeException | Error failure) {
      clearFailedStep(group, failure);
      throw failure;
    }
  }

  /**
   * 学習器をウォームアップする。レーンとレプリカを作り（{@link #parallel}）、各レーンで、そのレーンの最初のマイクロバッチの順伝播・損失・
   * 逆伝播を 1 回通して勾配を捨てる。ステップ数・学習率・最適化の状態・計測・損失の読み戻しには触れず、乱数も使わない。捨てた後の
   * パラメーターの .grad は未定義になり、ウォームアップしないときの最初のステップの前と同じ状態になる（{@link NetworkLane#forgetGradients}）。
   * そのため、ウォームアップしても学習した重みは変わらない。
   *
   * @param prepared ウォームアップに使うステップ（どの行でもよい）
   */
  void rehearse(StepFeed.Step prepared) {
    ParallelOptimizer group = parallel();
    List<Integer> active = new ArrayList<>();
    List<DataParallelGroup.LaneWork<NetworkLane, Boolean>> work = new ArrayList<>();
    for (int lane = 0; lane < prepared.lanes().size(); lane++) {
      List<Microbatch> parts = prepared.lanes().get(lane);
      if (parts.isEmpty()) {
        continue;
      }
      active.add(lane);
      work.add(worker -> rehearse(worker, parts.getFirst(), prepared.denominator()));
    }
    try {
      group.execute(active.stream().mapToInt(Integer::intValue).toArray(), work);
    } catch (IOException failure) {
      throw new UncheckedIOException("PRISM learner rehearsal failed", failure);
    }
  }

  /**
   * 1 つのマイクロバッチの順伝播・損失・逆伝播を通し、勾配を捨てる。戻り値は使わないが、レーンの処理の結果は null にできないので常に
   * {@code TRUE} を返す。
   */
  private Boolean rehearse(NetworkLane lane, Microbatch part, int denominator) {
    Pending pending = upload(lane, part);
    try (NDManager scope = pending.scope();
        GradientCollector collector = lane.newGradientCollector()) {
      StagedBatch.Sent sent = pending.upload().receive();
      AttentionTape tape = lane.attention == null ? null : new AttentionTape(lane.attention);
      Outputs outputs =
          lane.network.forward(
              new ParameterStore(scope, false),
              sent.inputs(),
              Pass.training(
                  lane.precision,
                  part.measured(),
                  part.auxiliary(),
                  tape,
                  part.certifiedTurnRows()));
      NDArray value =
          loss.total(outputs, sent.loss(), gain, denominator, part.share(), pair, false);
      backward(collector, tape, value);
    }
    lane.forgetGradients();
    return Boolean.TRUE;
  }

  /**
   * レーンのマイクロバッチを順に通し、勾配を溜める。戻り値は損失の和（読み戻さないステップは NaN）。
   *
   * <p>マイクロバッチ i の順伝播を積む前に、i+1 の転送を転送用のストリームに積む（{@link #upload}）。i+1 の配列は i+1 のマネージャーが
   * 持つので、i のマネージャーを閉じた後も、i+1 の計算を積み終えるまで残る。途中で失敗したら、転送を積んだだけの i+1 のマネージャーも閉じる。
   * 計算に使っていない配列なので、そのメモリは転送用のストリームの順で転送が済んだ後に使い回される。
   */
  private double backward(NetworkLane lane, List<Microbatch> parts, StepFeed.Step prepared) {
    double total = 0;
    boolean gpu = lane.manager().getDevice().isGpu();
    boolean readLoss = samplesLoss(step, gpu);
    long started = System.nanoTime();
    Pending next = upload(lane, parts.getFirst());
    transferNanos.add(System.nanoTime() - started);
    try {
      for (int index = 0; index < parts.size(); index++) {
        Microbatch part = parts.get(index);
        Pending current = next;
        next = null;
        try (NDManager scope = current.scope();
            GradientCollector collector = lane.newGradientCollector()) {
          long sending = System.nanoTime();
          if (index + 1 < parts.size()) {
            next = upload(lane, parts.get(index + 1));
          }
          StagedBatch.Sent sent = current.upload().receive();
          transferNanos.add(System.nanoTime() - sending);
          AttentionTape tape = lane.attention == null ? null : new AttentionTape(lane.attention);
          Outputs outputs =
              lane.network.forward(
                  new ParameterStore(scope, false),
                  sent.inputs(),
                  Pass.training(
                      lane.precision,
                      part.measured(),
                      part.auxiliary(),
                      tape,
                      part.certifiedTurnRows()));
          NDArray value =
              loss.total(
                  outputs, sent.loss(), gain, prepared.denominator(), part.share(), pair, readLoss);
          if (!gpu) {
            backward(collector, tape, value);
            total += value.getFloat();
          } else if (readLoss) {
            // 損失の読み戻し（ホストとの同期）は METRIC_EVERY ステップに 1 回だけ。読み戻しは逆伝播より先に予約しておく
            try (NDArray metric = value.reshape(1)) {
              try {
                lane.enqueueMetricReadback(metric);
                backward(collector, tape, value);
                total += lane.awaitMetricReadback()[0];
              } finally {
                lane.closeMetricReadback();
              }
            }
          } else {
            backward(collector, tape, value);
            total = Double.NaN;
          }
        }
      }
    } finally {
      if (next != null) {
        next.scope().close();
      }
    }
    return total;
  }

  /**
   * 新しいマネージャーを作り、マイクロバッチの転送をレーンの転送用のストリームに積む。失敗したらそのマネージャーを閉じる。
   *
   * @return 積んだ転送と、転送先の配列を持つマネージャー
   */
  private static Pending upload(NetworkLane lane, Microbatch part) {
    NDManager scope = lane.manager().newSubManager();
    try {
      return new Pending(scope, part.send(scope, lane.copyStream));
    } catch (RuntimeException | Error failure) {
      scope.close();
      throw failure;
    }
  }

  /** 損失から逆伝播する。自前の Attention の記録があれば、記録の逆伝播を使う。 */
  private static void backward(GradientCollector collector, AttentionTape tape, NDArray value) {
    if (tape == null) {
      collector.backward(value);
    } else {
      tape.backward(collector, value);
    }
  }

  private static void clearFailedStep(ParallelOptimizer group, Throwable failure) {
    try {
      group.clearGradients();
    } catch (RuntimeException | Error cleanup) {
      failure.addSuppressed(cleanup);
    }
  }

  /**
   * 勾配のノルムを上限でクリップしたステップ数の見積もりを返す。
   *
   * @return ステップ数（まだ 1 ステップも進めていなければ 0）
   */
  int clippedSteps() {
    return parallel == null ? 0 : parallel.clipped();
  }

  /**
   * 段ごとにかかった秒数を返す。
   *
   * @return {@link FitResult.Stage#TRANSFER} から {@link FitResult.Stage#OPTIMIZER} までの段の秒数（段の順）
   */
  double[] stageSeconds() {
    return new double[] {
      transferNanos.sum() / 1e9, computeNanos.sum() / 1e9, optimizerNanos.sum() / 1e9
    };
  }

  /**
   * データ並列のレーンを作る（1 回だけ）。
   *
   * @throws IllegalStateException 前にレーンを作るのに失敗したとき
   */
  private ParallelOptimizer parallel() {
    if (parallel != null) {
      return parallel;
    }
    if (laneFailure != null) {
      throw new IllegalStateException("The learner could not create its lanes", laneFailure);
    }
    List<NetworkLane> lanes = new ArrayList<>();
    ParallelOptimizer created = null;
    try {
      lanes.add(lane(0, canonical, network, false));
      PrismShape shape = network.shape();
      for (int index = 1; index < devices.size(); index++) {
        Model replica =
            Model.newInstance("epsilon-prism-v2-learner", devices.get(index), "PyTorch");
        try {
          PrismNetwork copy = new PrismNetwork(network.format(), shape);
          replica.setBlock(copy);
          copy.initialize(replica.getNDManager());
          DataParallelGroup.copyParameters(canonical, replica);
          lanes.add(lane(index, replica, copy, true));
        } catch (RuntimeException | Error failure) {
          replica.close();
          throw failure;
        }
      }
      // 更新に成功したステップの勾配は、連続バッファへ詰めるときに消える。途中で失敗したステップの残った勾配だけを別に捨てる
      created = new ParallelOptimizer(lanes, gradientClip);
      parallel = created;
      return created;
    } catch (RuntimeException | Error failure) {
      if (created != null) {
        try {
          created.close();
        } catch (RuntimeException closing) {
          failure.addSuppressed(closing);
        }
      } else {
        for (NetworkLane lane : lanes) {
          try {
            lane.close();
          } catch (RuntimeException closing) {
            failure.addSuppressed(closing);
          }
        }
      }
      laneFailure = failure;
      throw failure;
    }
  }

  /**
   * レーンを作り、作り終えたらそのデバイスの学習カーネルをレーンに渡す。作るのに失敗したら、学習カーネルは学習器が持ったままにする。
   *
   * @param index レーンの番号（デバイスの順）
   * @param model レーンのネットワークのモデル
   * @param network レーンのネットワーク
   * @param ownsModel レーンを閉じるときにモデルも閉じるか
   * @return 作ったレーン
   */
  private NetworkLane lane(int index, Model model, PrismNetwork network, boolean ownsModel) {
    Device device = devices.get(index);
    PtStream copyStream = device.isGpu() ? runtime.streams(device).h2d() : null;
    NetworkLane lane =
        new NetworkLane(model, network, ownsModel, runtime, copyStream, kernels[index]);
    kernels[index] = null;
    return lane;
  }

  /**
   * レーンに渡していない学習カーネルを閉じる。
   *
   * @param failure 閉じるきっかけの失敗（閉じるときの失敗をここに付ける。null なら最初の失敗を投げる）
   */
  private void closeKernels(Throwable failure) {
    RuntimeException first = null;
    for (int lane = 0; lane < kernels.length; lane++) {
      TrainingKernels open = kernels[lane];
      kernels[lane] = null;
      if (open == null) continue;
      try {
        open.close();
      } catch (RuntimeException closing) {
        if (failure != null) {
          failure.addSuppressed(closing);
        } else if (first == null) {
          first = closing;
        } else {
          first.addSuppressed(closing);
        }
      }
    }
    if (first != null) throw first;
  }

  /** 積んだ重みの更新が済むのを待つ。学習の途中でマスターのネットワークの重みを読む前に呼ぶ。 */
  void awaitUpdates() {
    if (pendingUpdates) {
      parallel.awaitParameterUpdates();
      pendingUpdates = false;
    }
  }

  /**
   * 書き出した AdamW の状態（モーメントと更新の回数）を読み戻し、終えたステップの数を設定する。次の更新の学習率は、その次のステップの
   * 値になる。
   *
   * @param state AdamW の状態のファイル（{@link #checkpoint} で書いたもの）
   * @param completedSteps 終えたステップの数
   * @throws IOException 読めないとき
   */
  void restore(Path state, int completedSteps) throws IOException {
    optimizer.loadState(canonical.getNDManager(), state);
    step = completedSteps;
  }

  /**
   * 重みの更新が済むのを待ってから、AdamW の状態（モーメントと更新の回数）を書き出す。
   *
   * @param state 書き出すファイル
   * @throws IOException 書けないとき
   */
  void checkpoint(Path state) throws IOException {
    if (pendingUpdates) parallel.awaitParameterUpdates();
    optimizer.saveState(state);
  }

  /**
   * 更新が済むのを待ってから、データ並列のレプリカ・連続バッファ・AdamW のモーメントを捨て、借りたストリームの処理が終わるのを待つ。
   * 重みはマスターのネットワークに残り、ストリームは閉じない。
   */
  @Override
  public void close() {
    try {
      if (pendingUpdates) {
        parallel.awaitParameterUpdates();
        pendingUpdates = false;
      }
    } finally {
      try (optimizer) {
        if (parallel != null) {
          parallel.close();
        }
      } finally {
        try {
          closeKernels(null);
        } finally {
          runtime.awaitIdle();
        }
      }
    }
  }

  /**
   * 転送を積んだマイクロバッチ。
   *
   * @param scope 転送先の配列を持つマネージャー（そのマイクロバッチの計算を積み終えたら閉じる）
   * @param upload 積んだ転送
   */
  private record Pending(NDManager scope, StagedBatch.Upload upload) {}

  /**
   * GPU のデバイスで、そのモデルの学習演算を持つプロバイダーの学習カーネルを開く。
   *
   * @param device レーンのデバイス
   * @param network 学習するネットワーク
   * @param stream レーンの計算ストリーム（CPU のデバイスでは使わない）
   * @return 学習カーネル（CPU のデバイスか、対応するプロバイダーが無ければ null）
   */
  static TrainingKernels training(Device device, PrismNetwork network, PtStream stream) {
    if (!device.isGpu()) return null;
    var format = network.format();
    var cap = BatchPlan.Capacity.standard(format);
    var request = KernelDevices.request(network, device, cap, KernelProvider.Use.TRAINING);
    return KernelProviders.training(request, KernelProviders.discover())
        .map(provider -> provider.openTraining(request, stream.getId()))
        .orElse(null);
  }

  /** 1 つのデバイスのレーン。ネットワークと計算の精度、GPU なら計算ストリームに積む Attention の演算と転送用のストリームを持つ。 */
  private static final class NetworkLane extends DataParallelGroup.Lane {

    private final PrismNetwork network;
    private final Precision precision;

    /**
     * マイクロバッチの入力を転送するストリーム。GPU のレーンだけが持ち、学習器のランタイムにあるそのデバイスの h2d のストリームを使って、
     * 計算ストリームとは別に順に転送する。CPU のレーンでは null で、同期して転送する。
     */
    private final PtStream copyStream;

    /**
     * バックボーンの Attention と正規化の専用カーネル。レーンのデバイスに対応する学習カーネルが無ければ null になり、
     * DJL の演算を使う。レーンを閉じるときに閉じる。
     */
    private final TrainingKernels attention;

    /**
     * レーンを作る。親のクラスがイベントを作った後は、失敗しうる処理をしない（作りかけのレーンは誰も閉じないため）。
     *
     * @param copyStream 転送用のストリーム（CPU のレーンは null）
     * @param attention このレーンが持つ学習カーネル（無ければ null）
     */
    NetworkLane(
        Model model,
        PrismNetwork network,
        boolean ownsModel,
        NetworkRuntime runtime,
        PtStream copyStream,
        TrainingKernels attention) {
      super(model, ownsModel, runtime);
      this.network = network;
      precision = model.getNDManager().getDevice().isGpu() ? Precision.BFLOAT16 : Precision.FLOAT32;
      this.copyStream = copyStream;
      this.attention = attention;
    }

    /**
     * パラメーターの .grad を未定義に戻す（レーンの計算ストリームの上で呼ぶ）。0 で埋めると、次の逆伝播が 0 に足す形になり、勾配の −0 が
     * +0 に変わりうる。そのため未定義に戻し、ウォームアップしないときと同じ状態にする。勾配を詰めるパッカーとそのバッファは、.grad を
     * 戻すためだけに作ってすぐに捨てる。
     */
    void forgetGradients() {
      NDList parameters = new NDList();
      long elements = 0;
      for (Parameter parameter : network.getParameters().values()) {
        NDArray array = parameter.getArray();
        parameters.add(array);
        elements += array.size();
      }
      PtEngine engine = (PtEngine) manager().getEngine();
      try (NDArray destination = manager().zeros(new Shape(elements), DataType.BFLOAT16);
          PtFlatGradientPacker packer = engine.newFlatGradientPacker(parameters, destination)) {
        packer.clearParameterGradients();
      }
    }

    @Override
    protected void closeRuntime() {
      if (attention != null) {
        attention.close();
      }
    }
  }

  /**
   * 一緒に更新するパラメーターの組。全てのパラメーターを 1 つの組で更新する。補助の行の無いレーンには補助のヘッドの勾配が無く、どの行も
   * 補助のヘッドに届かないステップもあるので、勾配の欠けと 0 の勾配を許す。
   */
  private enum ParameterSet implements DataParallelGroup.ParameterGroup {
    ALL;

    @Override
    public boolean includes(String parameter) {
      return true;
    }

    @Override
    public boolean allowsMissingGradients() {
      return true;
    }

    @Override
    public boolean allowsZeroGradient() {
      return true;
    }
  }

  /**
   * FP32 の連続バッファで AdamW を行うデータ並列の組。勾配を準備するときに、勾配のノルムをデバイスの上で測って上限でクリップし、
   * クリップしたステップ数を見積もる（報告にだけ使う）。
   */
  private static final class ParallelOptimizer extends DataParallelGroup<NetworkLane> {

    private final float gradientClip;
    private int clipped;
    private int steps;

    ParallelOptimizer(List<NetworkLane> lanes, float gradientClip) {
      super(lanes);
      this.gradientClip = gradientClip;
    }

    @Override
    protected void prepareGradient(ParameterGroup group, NDArray gradient) {
      steps++;
      if (gradientClip <= 0) {
        return;
      }
      try (NDManager temporary = gradient.getManager().newSubManager()) {
        // 倍率 min(1, 上限 / ノルム) をデバイスの上で作って掛ける（ホストへ値を戻さない）
        NDArray squared = gradient.square();
        squared.attach(temporary);
        NDArray norm = squared.sum().sqrt();
        norm.attach(temporary);
        NDArray factor = norm.maximum(gradientClip).pow(-1).mul(gradientClip);
        factor.attach(temporary);
        if (steps % METRIC_EVERY == 1) {
          float value = norm.getFloat();
          if (!Float.isFinite(value)) {
            throw new IllegalStateException("Nonfinite gradient norm");
          }
          if (value > gradientClip) {
            clipped += METRIC_EVERY;
          }
        }
        gradient.muli(factor);
      }
    }

    int clipped() {
      return clipped;
    }
  }
}
