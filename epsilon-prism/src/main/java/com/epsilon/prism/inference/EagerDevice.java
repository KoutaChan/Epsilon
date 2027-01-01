package com.epsilon.prism.inference;

import ai.djl.Device;
import ai.djl.engine.InferenceMode;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.pytorch.engine.PtNDArray;
import ai.djl.pytorch.engine.PtStream;
import com.epsilon.agent.runtime.DecisionDevicePipeline.Slot;
import com.epsilon.agent.runtime.DecisionDevicePipeline.Work;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.base.torch.Torch;
import com.epsilon.prism.model.NetworkInputs;
import com.epsilon.prism.model.PrismNetwork;
import com.epsilon.prism.model.Staging;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;

/** PyTorch の演算だけで計算する GPU のモデル。専用カーネルの無い GPU でも動く。 */
final class EagerDevice implements DeviceInference {

  /** 1 つのデバイスで同時に計算する、トークンの数の上限。トークンの組ごとの関係のコードが、デバイスのメモリに収まる大きさ。 */
  static final int TOKENS = 160_000;

  private final NDManager manager;
  private final PrismNetwork network;
  private final Precision precision;
  private final EncodingPool encodings;

  /** スロットごとの計算のストリーム。別のスロットの計算を待たずに進める。 */
  private final Map<Slot, PtStream> streams = new ConcurrentHashMap<>();

  private EagerDevice(NDManager manager, PrismNetwork network, Precision precision, int slots) {
    this.manager = manager;
    this.network = network;
    this.precision = precision;
    encodings =
        new EncodingPool(
            network.header().format(),
            TOKENS / (slots * network.networks()),
            ByteBuffer::allocateDirect);
  }

  /**
   * 保存したモデルを GPU に読む。
   *
   * @param slots GPU で同時に計算する要求の数
   */
  static EagerDevice open(Path model, Device device, Precision precision, int slots)
      throws IOException {
    NDManager manager = Torch.manager(device);
    try {
      return new EagerDevice(manager, PrismNetwork.load(model, manager), precision, slots);
    } catch (IOException | RuntimeException | Error failure) {
      manager.close();
      throw failure;
    }
  }

  @Override
  public EncodingPool encodings() {
    return encodings;
  }

  @Override
  public Work work(Encoding encoding, CompletableFuture<Void> result) {
    return new EagerWork(encoding, result);
  }

  private PtStream stream(Slot slot) {
    return streams.computeIfAbsent(slot, opened -> Torch.stream(manager.getDevice()));
  }

  @Override
  public void close() {
    streams.values().forEach(PtStream::close);
    manager.close();
  }

  /** 入力は用意のスレッドで同期して送り、計算はスロットのストリームに出す。 */
  private final class EagerWork extends InferenceWork {

    private final Encoding encoding;
    private final List<NetworkInputs> inputs = new ArrayList<>();
    private NDManager scope;

    EagerWork(Encoding encoding, CompletableFuture<Void> result) {
      super(encoding, network.networks(), result);
      this.encoding = encoding;
    }

    @Override
    public void stage(Slot slot) {
      scope = manager.newSubManager();
      try (InferenceMode mode = manager.getEngine().newInferenceMode();
          var stream = slot.h2dStream().openScope()) {
        for (Encoding.Part part : encoding.parts()) {
          var staging = new Staging();
          inputs.add(NetworkInputs.stage(scope, part.batch(), staging));
          staging.send(scope);
        }
      } catch (RuntimeException | Error failure) {
        scope.close();
        throw failure;
      }
    }

    @Override
    PtStream stream(Slot slot) {
      return EagerDevice.this.stream(slot);
    }

    @Override
    void compute(Slot slot) {
      // 答えを受け取る配列は推論モードの外で作る。中で作ると、完了を待つスレッドから書けない。
      slot.prepareOutput((PtNDArray) scores());
    }

    private NDArray scores() {
      try (InferenceMode mode = manager.getEngine().newInferenceMode()) {
        var scores = new NDList();
        for (NetworkInputs part : inputs) {
          for (int index = 0; index < network.networks(); index++) {
            scores.add(network.scores(part, index, precision));
          }
        }
        return scores.size() == 1 ? scores.head() : NDArrays.concat(scores);
      }
    }

    @Override
    FloatBuffer scores(Slot slot) {
      return slot.outputFloats();
    }

    @Override
    public void release(Slot slot) {
      scope.close();
    }
  }
}
