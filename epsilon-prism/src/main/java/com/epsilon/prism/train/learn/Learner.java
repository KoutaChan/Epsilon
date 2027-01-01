package com.epsilon.prism.train.learn;

import ai.djl.Device;
import ai.djl.ndarray.NDManager;
import com.epsilon.base.torch.Torch;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.model.KernelDeclaration;
import com.epsilon.prism.model.ModelHeader;
import com.epsilon.prism.model.PrismShape;
import com.epsilon.prism.train.compare.Comparison;
import java.io.DataInput;
import java.io.DataOutput;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;

/** 並べたネットワークを 1 台の GPU に置き、それぞれを自分の比較で 1 歩ずつ進める。 */
public final class Learner implements AutoCloseable {
  private final ModelHeader header;
  private final Parameters parameters;
  private final NDManager owner;
  private final GpuQueue queue;
  private final TrainingInputs inputs;
  private final List<NetworkUpdate> networks = new ArrayList<>();
  private long steps;
  private boolean closed;

  /** 白紙から始める。最初の 1 本は seed、残りは seed と本の番号から種を決める。 */
  public Learner(
      Device device,
      ModelHeader header,
      ObjectiveSettings objective,
      UpdateSettings update,
      long seed) {
    if (!device.isGpu()) throw new IllegalArgumentException("Expected a GPU, got " + device);
    if (!(header.shape() instanceof PrismShape.V4 shape)
        || shape.river() != KernelDeclaration.RIVER
        || header.reward() == null
        || header.format() != shape.format(header.format().variant())) {
      throw new IllegalArgumentException("Expected a trainable V4 model with rewards: " + header);
    }
    if (update.rows() < 1
        || update.bundle() < 1
        || update.streams() < 1
        || update.adam().axes() < 1) {
      throw new IllegalArgumentException("Invalid update settings: " + update);
    }
    this.header = header;
    parameters = new Parameters(shape, header.format());
    owner = Torch.manager(device);
    try {
      queue = new GpuQueue(owner, update.streams(), shape.networks());
      try {
        queue.each(
            (k, stream) ->
                networks.add(
                    new NetworkUpdate(
                        owner,
                        stream,
                        header,
                        objective,
                        update,
                        parameters,
                        parameters.initial(seed, k))));
        inputs = new TrainingInputs(owner, header.format(), update, header.reward().utilities());
      } catch (RuntimeException | Error failure) {
        queue.close();
        throw failure;
      }
    } catch (RuntimeException | Error failure) {
      owner.close();
      throw failure;
    }
  }

  /** {@link #encode} の 1 回分の入力が使う、ダイレクトバッファの大きさの上限（バイト）。 */
  public static long inputBytes(InputFormat format, UpdateSettings update) {
    return TrainingInputs.bytes(format, update);
  }

  /**
   * 1 本の 1 歩分の比較を、イベントの数の順に並べて {@link UpdateSettings#parts()} 束に分ける。
   * 入力のメモリは、{@link #step} に渡した後の歩から使い回す。このメソッドだけは複数のスレッドから同時に呼べる。
   *
   * @param fresh その本が初めて読む比較か。成績を分けて数える
   * @param weights 価値の損失に掛ける重み。比較の倍率は別に掛ける
   * @param finish 終わり方の損失の係数
   */
  public Step encode(List<Comparison> rows, boolean[] fresh, float[] weights, double finish) {
    return inputs.encode(rows, fresh, weights, finish);
  }

  /**
   * 全てのネットワークを 1 歩進める。計算の終わりは待たない。
   *
   * @param steps 本の順に並べた、この学習器で作った未使用の入力
   * @param scale 学習率に掛ける倍率
   * @param cooling 学習率を下げる区間か。終わり方の勾配を幹へ流す割合を変える
   */
  public void step(List<Step> steps, double scale, boolean cooling) {
    if (steps.size() != networks.size()
        || new HashSet<>(steps).size() != steps.size()
        || !Double.isFinite(scale)
        || scale < 0) {
      throw new IllegalArgumentException(
          "Expected one distinct step per network ("
              + networks.size()
              + "), got "
              + steps.size()
              + " with scale "
              + scale);
    }
    for (int k = 0; k < steps.size(); k++) {
      var step = steps.get(k);
      if (step == null || step.owner != inputs || step.sent) {
        throw new IllegalArgumentException("Invalid or reused step for network " + k);
      }
    }
    this.steps++;
    queue.step(networks, inputs, steps, this.steps, scale, cooling);
  }

  /** 進めた歩の数。 */
  public long steps() {
    return steps;
  }

  /** 今の重みを、配布する形のモデルとして、まだ無いディレクトリに書く。 */
  public void write(Path directory) throws IOException {
    parameters.write(directory, header, weights());
  }

  /** 配布前の FP32 の全ての重みを本の順に取り出す。 */
  List<Parameters.Weights> weights() {
    var weights = new ArrayList<Parameters.Weights>();
    queue.each((k, stream) -> weights.add(networks.get(k).state.weights()));
    return weights;
  }

  /** 前に読んだ時から後の、更新する前の成績。 */
  public Report report() {
    var total = new Statistics.Total();
    queue.each((k, stream) -> networks.get(k).statistics.collect(total));
    return total.report();
  }

  /** 全ての歩を終えて、重みと最適化の状態を FP32 で書く。 */
  public void save(DataOutput out) throws IOException {
    TrainingState.writeShape(out, header, steps);
    queue.each((k, stream) -> networks.get(k).state.save(out));
  }

  /** 同じルールと形の学習を続きから始める。配点は作成時の物を使う。 */
  public void restore(DataInput in) throws IOException {
    long time = TrainingState.readShape(in, header);
    queue.each((k, stream) -> networks.get(k).restore(in, time));
    steps = time;
  }

  /** 計算が終わってから、入力と重みを解放する。 */
  @Override
  public void close() {
    if (closed) return;
    closed = true;
    try (owner;
        inputs;
        queue) {
      // ストリーム、入力、マネージャーの順に、途中で失敗しても全て閉じる。
    }
  }
}
