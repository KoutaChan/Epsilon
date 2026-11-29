package com.epsilon.prism.policy;

import ai.djl.Device;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.pytorch.engine.PtEngine;
import ai.djl.pytorch.engine.PtEvent;
import ai.djl.pytorch.engine.PtNDManager;
import com.epsilon.agent.runtime.DecisionDevicePipeline;
import com.epsilon.prism.backend.WeightPack;
import com.epsilon.prism.input.HostBatch;
import com.epsilon.prism.input.InputBlob.Axis;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.IdentityHashMap;
import java.util.Map;
import java.util.function.IntFunction;
import java.util.function.Supplier;

/**
 * 専用カーネルで推論するバックエンド（デバイス 1 つ分）。重みを各スロットの実行計画に公開し、バッチの入力転送からスコアの読み出しまでをレーンのストリームに積む。s はスロットごとのページ固定のバッファに、
 * バッチの順に、バッチの中では手の順に詰める。
 *
 * <p>レーンを開くときに作業領域を確保し、重みをコピーする。スロットごとに別のレーンを使う。
 */
final class NativeInference implements DeviceInference {
  /**
   * スロット 1 つ分の順伝播。本番では GPU の計算ストリームと実行計画を使い、テストでは CPU の参照実装を使う。スレッドセーフではない。
   */
  interface Lane extends AutoCloseable {

    /**
     * バッチ 1 つの順伝播を積む: blob の H2D、実行計画の順伝播、s の D2H。
     *
     * @param batch 確定したバッチ（blob はページ固定の direct ByteBuffer）
     * @param out s を書く先（位置 0 から、バッチの手の数だけの FP32 を書く。little-endian の direct ByteBuffer）
     * @param version 期待するネットワークのバージョン（コピーした重みのバージョンと違えば例外）
     */
    void submit(HostBatch batch, ByteBuffer out, long version);

    /**
     * 積んだ処理の後にイベントを記録する。
     *
     * @param event 記録するイベント
     */
    void record(PtEvent event);

    /** 積んだ処理が終わるのを待つ。 */
    void synchronize();

    @Override
    void close();
  }

  /** 重みをコピーしたレーンを作るファクトリ。 */
  @FunctionalInterface
  interface Lanes {

    /**
     * @param device デバイス
     * @param pack コピーする重み
     * @return 重みをコピーしたレーン
     */
    Lane open(Device device, WeightPack pack);
  }

  private final Device device;
  private final long version;
  private final int capacity;
  private final NDManager pinned;
  private final Lane[] lanes;
  private final ByteBuffer[] outputs;
  private final FloatBuffer[] scores;
  private final Map<DecisionDevicePipeline.Slot, Integer> bound = new IdentityHashMap<>();

  private NativeInference(
      Device device,
      long version,
      int capacity,
      NDManager pinned,
      Lane[] lanes,
      ByteBuffer[] outputs) {
    this.device = device;
    this.version = version;
    this.capacity = capacity;
    this.pinned = pinned;
    this.lanes = lanes;
    this.outputs = outputs;
    scores = new FloatBuffer[outputs.length];
    for (int lane = 0; lane < outputs.length; lane++) {
      scores[lane] = outputs[lane].asFloatBuffer();
    }
  }

  /**
   * レーンを作り、重みをコピーする。
   *
   * @param device デバイス
   * @param pack 重み（バージョン番号は方策のバージョン）
   * @param count レーンの数（GPU ではスロットの数。呼び出しスレッドから直接呼ぶだけなら 1）
   * @param capacity 1 回の受付で返す s の数の上限
   * @param lanes レーンを作るファクトリ
   * @return 専用カーネルの推論バックエンド
   */
  static NativeInference open(
      Device device, WeightPack pack, int count, int capacity, Lanes lanes) {
    return open(device, pack.version(), count, capacity, () -> lanes.open(device, pack));
  }

  static NativeInference open(
      Device device, long generation, int count, int capacity, Supplier<Lane> lanes) {
    if (count < 1 || capacity < 1) {
      throw new IllegalArgumentException(
          "native inference needs lanes and scores: " + count + ", " + capacity);
    }
    PtNDManager pinned = (PtNDManager) NDManager.newBaseManager(Device.cpu(), PtEngine.ENGINE_NAME);
    Lane[] opened = null;
    try {
      ByteBuffer[] outputs = new ByteBuffer[count];
      opened =
          openLanes(
              count,
              lane -> {
                outputs[lane] =
                    pinned
                        .allocatePinned(capacity, DataType.FLOAT32)
                        .getByteBuffer()
                        .order(ByteOrder.LITTLE_ENDIAN);
                return lanes.get();
              });
      return new NativeInference(device, generation, capacity, pinned, opened, outputs);
    } catch (RuntimeException | Error failure) {
      if (opened != null) closeAfterFailure(opened, failure);
      try {
        pinned.close();
      } catch (RuntimeException | Error problem) {
        failure.addSuppressed(problem);
      }
      throw failure;
    }
  }

  /** 全スロットへの公開を終えた世代だけを提出側に返す。 */
  static Lane[] openLanes(int count, IntFunction<Lane> publish) {
    Lane[] lanes = new Lane[count];
    try {
      for (int slot = 0; slot < count; ++slot) lanes[slot] = publish.apply(slot);
      return lanes;
    } catch (RuntimeException | Error failure) {
      closeAfterFailure(lanes, failure);
      throw failure;
    }
  }

  private static void closeAfterFailure(Lane[] lanes, Throwable failure) {
    for (Lane lane : lanes) {
      if (lane == null) continue;
      try {
        lane.close();
      } catch (RuntimeException | Error problem) {
        failure.addSuppressed(problem);
      }
    }
  }

  @Override
  public Device device() {
    return device;
  }

  /** 呼び出しスレッドから直接呼ぶときは最初のレーンを使い、呼び出しを 1 つずつ通す。 */
  @Override
  public synchronized FloatBuffer score(Encoding encoding) {
    try {
      submit(0, encoding);
      lanes[0].synchronize();
    } catch (RuntimeException | Error failure) {
      try {
        lanes[0].synchronize();
      } catch (RuntimeException | Error pending) {
        failure.addSuppressed(pending);
      }
      throw failure;
    }
    float[] copy = new float[encoding.actions()];
    scores[0].get(0, copy);
    return FloatBuffer.wrap(copy);
  }

  @Override
  public SlotWork work(Encoding encoding) {
    return new Work(encoding);
  }

  /** バッチごとの順伝播をレーンのストリームに積む。スコアの出力先は受付内のバッチ順に並ぶ。 */
  private void submit(int lane, Encoding encoding) {
    int offset = 0;
    for (Encoding.Chunk chunk : encoding.chunks()) {
      HostBatch batch = chunk.batch().input();
      int actions = batch.plan().count(Axis.ACTION);
      if (offset + actions > capacity) {
        throw new IllegalStateException("a policy batch holds more than " + capacity + " actions");
      }
      ByteBuffer out =
          outputs[lane]
              .slice(offset * Float.BYTES, actions * Float.BYTES)
              .order(ByteOrder.LITTLE_ENDIAN);
      lanes[lane].submit(batch, out, version);
      offset += actions;
    }
  }

  /** スロットに割り当てたレーンの番号を返す。 */
  private synchronized int bind(DecisionDevicePipeline.Slot slot) {
    Integer lane = bound.get(slot);
    if (lane == null) {
      if (bound.size() == lanes.length) {
        throw new IllegalStateException(
            "PRISM native inference has " + lanes.length + " lanes for more device slots");
      }
      lane = bound.size();
      bound.put(slot, lane);
    }
    return lane;
  }

  /** レーンとページ固定のバッファを解放する。レーンは実行計画を先に、そのストリームを後に閉じる。 */
  @Override
  public void close() {
    Throwable failure = null;
    for (Lane lane : lanes) {
      try {
        lane.close();
      } catch (RuntimeException | Error problem) {
        if (failure == null) {
          failure = problem;
        } else {
          failure.addSuppressed(problem);
        }
      }
    }
    try {
      pinned.close();
    } catch (RuntimeException | Error problem) {
      if (failure == null) {
        failure = problem;
      } else {
        failure.addSuppressed(problem);
      }
    }
    if (failure instanceof RuntimeException problem) {
      throw problem;
    }
    if (failure instanceof Error problem) {
      throw problem;
    }
  }

  /** スロットで行う 1 回の受付。バッチごとの順伝播を、その受付のレーンのストリームに積む（H2D も同じストリーム）。 */
  private final class Work implements SlotWork {
    private final Encoding encoding;
    private int lane = -1;
    private boolean recorded;

    Work(Encoding encoding) {
      this.encoding = encoding;
    }

    @Override
    public void submit(DecisionDevicePipeline.Slot slot) {
      lane = bind(slot);
      try {
        NativeInference.this.submit(lane, encoding);
      } catch (RuntimeException | Error problem) {
        // 前のバッチの処理はもう積まれているので、その後にイベントを記録してから投げる
        try {
          lanes[lane].record(slot.computeReady());
          recorded = true;
        } catch (RuntimeException | Error recordingFailure) {
          problem.addSuppressed(recordingFailure);
        }
        throw problem;
      }
      lanes[lane].record(slot.computeReady());
      recorded = true;
    }

    @Override
    public boolean settle(DecisionDevicePipeline.Slot slot, Throwable problem) {
      if (lane < 0) {
        return true;
      }
      if (!recorded) {
        problem.addSuppressed(
            new IllegalStateException("PRISM native stream completion could not be recorded"));
        return false;
      }
      try {
        slot.computeReady().synchronize();
        return true;
      } catch (Throwable synchronizationFailure) {
        problem.addSuppressed(synchronizationFailure);
        return false;
      }
    }

    @Override
    public FloatBuffer scores(DecisionDevicePipeline.Slot slot) {
      return scores[lane];
    }

    /** レーンはスロットに割り当てたまま使い回すので、受付ごとに解放するものはない。 */
    @Override
    public void close() {}
  }
}
