package com.epsilon.agent.runtime;

import ai.djl.Device;
import ai.djl.pytorch.engine.PtEvent;
import ai.djl.pytorch.engine.PtStream;
import ai.djl.pytorch.engine.PtStreamScope;
import com.epsilon.base.torch.Torch;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * 1 つの処理（収集・学習・評価）がネットワークを動かすためのランタイム。持つのは、推論の受付（{@link InferenceDispatcher}）、GPU ごとの
 * 3 本のストリーム（{@link Streams}）とその上で動く推論のパイプライン、入力を符号化するスレッドプール。GPU のリソースは使うときに
 * 作り、CPU だけの処理では作らない。
 *
 * <p>PyTorch の作業領域のキャッシュはストリームごとにあるので、学習器は反復をまたいで同じランタイムからストリームを借りる。借り直すと、
 * 前の作業領域が使われないまま残る。学習だけに使うランタイム（{@link #forLearning}）は、ストリームを貸して処理の終わりを待つだけで、
 * 推論は実行しない。
 */
public final class NetworkRuntime implements AutoCloseable {

  /** 行数がこれより少なければ、符号化を分けずに 1 つのタスクで済ませる。 */
  private static final int SERIAL_ROWS = 128;

  /** 符号化のタスク 1 つが受け持つ行数の目安。 */
  private static final int ROWS_PER_TASK = 64;

  /** GPU ごとに同時に実行するバッチの数の上限。 */
  private static final int MAX_SLOTS = 4;

  /** 符号化のスレッド数。学習だけに使うランタイムでは 0。 */
  private final int encodingWorkers;

  /** GPU ごとに同時に実行するバッチの数。学習だけに使うランタイムでは 0。 */
  private final int slots;

  private final int readyBatches;
  private final InferenceDispatcher dispatcher = new InferenceDispatcher();
  private final Map<Device, Streams> devices = new LinkedHashMap<>();
  private ExecutorService encoder;
  private boolean closed;

  /**
   * @param encodingWorkers 入力を符号化するスレッド数
   * @param slots GPU ごとに同時に実行するバッチの数（1〜4）
   * @param readyBatches GPU ごとに、符号化を終えて実行を待てるバッチの数（同時に実行するバッチの数以上）
   */
  public NetworkRuntime(int encodingWorkers, int slots, int readyBatches) {
    if (encodingWorkers < 1) {
      throw new IllegalArgumentException("Encoding workers must be positive: " + encodingWorkers);
    }
    if (slots < 1 || slots > MAX_SLOTS || readyBatches < slots) {
      throw new IllegalArgumentException(
          "GPU slots must be in [1, "
              + MAX_SLOTS
              + "] and ready batches must cover them: "
              + slots
              + '/'
              + readyBatches);
    }
    this.encodingWorkers = encodingWorkers;
    this.slots = slots;
    this.readyBatches = readyBatches;
  }

  public NetworkRuntime(InferenceSettings settings) {
    this(settings.encoders(), settings.slots(), settings.readyBatches());
  }

  private NetworkRuntime() {
    encodingWorkers = 0;
    slots = 0;
    readyBatches = 0;
  }

  /**
   * 学習だけに使うランタイムを作る。GPU のストリームを貸し、閉じるときに全てのストリームの処理を待つ。
   * 入力の符号化と推論のパイプラインは持たないので、{@link #encodeRows}・{@link #lease}・{@link #slots} を呼ぶと
   * IllegalStateException を投げる。
   */
  public static NetworkRuntime forLearning() {
    return new NetworkRuntime();
  }

  public InferenceDispatcher dispatcher() {
    return dispatcher;
  }

  /**
   * GPU ごとに同時に実行するバッチの数。
   *
   * @throws IllegalStateException 学習だけに使うランタイムのとき
   */
  public int slots() {
    requireInference();
    return slots;
  }

  /** GPU の 3 本のストリームを借りる。ストリームを閉じるのはこのランタイムで、借りた側は閉じない。 */
  public synchronized Streams streams(Device device) {
    if (closed) {
      throw new IllegalStateException("The network runtime is closed");
    }
    if (!device.isGpu()) {
      throw new IllegalArgumentException("Streams need a GPU device: " + device);
    }
    return devices.computeIfAbsent(device, Streams::new);
  }

  /**
   * GPU の推論のパイプラインを借りる。同じ GPU のモデルは 1 つのパイプラインを共有する。
   *
   * @throws IllegalStateException 学習だけに使うランタイムのとき
   */
  public DecisionDevicePipeline.Lease lease(Device device) {
    requireInference();
    return DecisionDevicePipeline.acquire(streams(device), slots, readyBatches);
  }

  /**
   * どの GPU の推論のパイプラインも、失敗でリソースを隔離していないことを確かめる。隔離は解けないので、隔離したパイプラインのある GPU では、
   * このランタイムはもう推論できない。
   *
   * @throws IllegalStateException 隔離したパイプラインがあるとき
   */
  public synchronized void requireUsable() {
    for (Streams streams : devices.values()) {
      DecisionDevicePipeline.requireNotQuarantined(streams);
    }
  }

  /**
   * 行を互いに重ならない範囲に分けて、符号化のスレッドプールで書く。全ての範囲を書き終えたときに完了する。
   *
   * @param rows 先頭から書く行数
   * @param encoder 1 つの範囲の行を書く処理。戻るまでに、借りた作業領域を返す
   * @throws IllegalStateException 学習だけに使うランタイムのとき
   */
  public CompletableFuture<Void> encodeRows(int rows, RangeEncoder encoder) {
    requireInference();
    int tasks = rows < SERIAL_ROWS ? 1 : Math.min(encodingWorkers, rows / ROWS_PER_TASK);
    return scheduleRows(rows, tasks, encoder);
  }

  /** 処理の最後に呼ぶ。呼ぶ前に、全ての借り手と終わっていない処理を閉じておく。 */
  @Override
  public synchronized void close() {
    if (closed) {
      return;
    }
    try {
      dispatcher.close();
      if (encoder != null) {
        encoder.close();
      }
      for (Streams streams : devices.values()) {
        DecisionDevicePipeline.requireReleased(streams);
        streams.awaitIdle();
      }
    } finally {
      closed = true;
    }
    Throwable failure = null;
    for (Streams streams : devices.values()) {
      failure = closeAfter(streams.d2h, failure);
      failure = closeAfter(streams.h2d, failure);
      failure = closeAfter(streams.compute, failure);
    }
    devices.clear();
    if (failure instanceof RuntimeException runtime) {
      throw runtime;
    }
    if (failure instanceof Error error) {
      throw error;
    }
  }

  /** 1 つの範囲（始まりを含み、終わりを含まない）の行を書く処理。戻るまでに、借りた作業領域を返す。 */
  @FunctionalInterface
  public interface RangeEncoder {
    void encode(int fromInclusive, int toExclusive);
  }

  private void requireInference() {
    if (slots == 0) {
      throw new IllegalStateException("A runtime for learning has no inference slots or encoders");
    }
  }

  private synchronized CompletableFuture<Void> scheduleRows(
      int rows, int tasks, RangeEncoder encodeRange) {
    if (closed) {
      throw new IllegalStateException("The network runtime is closed");
    }
    if (encoder == null) {
      encoder =
          Executors.newFixedThreadPool(
              encodingWorkers, Thread.ofPlatform().daemon().name("epsilon-encode-", 0).factory());
    }
    CompletableFuture<?>[] parts = new CompletableFuture<?>[tasks];
    for (int task = 0; task < tasks; task++) {
      int from = task * rows / tasks;
      int to = (task + 1) * rows / tasks;
      parts[task] = CompletableFuture.runAsync(() -> encodeRange.encode(from, to), encoder);
    }
    return CompletableFuture.allOf(parts);
  }

  private static Throwable closeAfter(PtStream stream, Throwable failure) {
    try {
      stream.close();
    } catch (RuntimeException | Error closeFailure) {
      if (failure == null) {
        return closeFailure;
      }
      failure.addSuppressed(closeFailure);
    }
    return failure;
  }

  /** 1 つの GPU の 3 本のストリーム（入力の転送・計算・出力の転送）。モデルもテンソルも持たない。借りる側は閉じない。 */
  public static final class Streams {

    private final Device device;
    private final PtStream compute;
    private final PtStream h2d;
    private final PtStream d2h;

    /** この GPU の推論のパイプライン。借り手が無ければ null。このオブジェクトのロックを取って読み書きする。 */
    DecisionDevicePipeline pipeline;

    private Streams(Device device) {
      this.device = device;
      compute = Torch.stream(device);
      PtStream createdH2d = null;
      try {
        createdH2d = Torch.stream(device);
        d2h = Torch.stream(device);
        h2d = createdH2d;
      } catch (RuntimeException | Error failure) {
        if (createdH2d != null) {
          closeAfter(createdH2d, failure);
        }
        closeAfter(compute, failure);
        throw failure;
      }
    }

    public Device device() {
      return device;
    }

    public PtStream compute() {
      return compute;
    }

    public PtStream h2d() {
      return h2d;
    }

    public PtStream d2h() {
      return d2h;
    }

    private void awaitIdle() {
      for (PtStream stream : List.of(h2d, compute, d2h)) {
        try (PtEvent completion = stream.newEvent()) {
          try (PtStreamScope ignored = stream.openScope()) {
            completion.record();
          }
          completion.synchronize();
        }
      }
    }
  }
}
