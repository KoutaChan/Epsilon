package com.epsilon.prism.inference;

import ai.djl.Device;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.pytorch.engine.PtStream;
import com.epsilon.agent.runtime.DecisionDevicePipeline.Slot;
import com.epsilon.agent.runtime.DecisionDevicePipeline.Work;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.base.torch.Torch;
import com.epsilon.prism.Resources;
import com.epsilon.prism.input.BatchPlan;
import com.epsilon.prism.input.InputBlob.Axis;
import com.epsilon.prism.kernel.InferencePlan;
import com.epsilon.prism.model.KernelDeclaration;
import com.epsilon.prism.model.ModelHeader;
import com.epsilon.prism.model.PrismNetwork;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.Map;
import java.util.Queue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;

/** 専用のカーネルで計算する GPU のモデル。 */
final class KernelDevice implements DeviceInference {

  /**
   * スロット 1 つが使う、計算のストリームと計画。
   *
   * @param output 答えを受け取る、ページを固定したメモリ
   */
  private record Lane(PtStream stream, InferencePlan plan, ByteBuffer output) {}

  private final Resources resources;
  private final int networks;
  private final EncodingPool encodings;
  private final Queue<Lane> unused = new ArrayDeque<>();
  private final Map<Slot, Lane> lanes = new ConcurrentHashMap<>();

  private KernelDevice(
      PrismNetwork network, Device device, int maxBatch, int slots, Resources resources) {
    this.resources = resources;
    networks = network.networks();
    var header = network.header();
    int elements = outputElements(header, maxBatch);
    var capacity = BatchPlan.Capacity.of(header.format(), maxBatch);
    int[] declaration = KernelDeclaration.of(header, capacity);
    var pinned = resources.add(Torch.cpu());
    encodings =
        new EncodingPool(
            header.format(),
            Integer.MAX_VALUE,
            bytes -> pinned.allocatePinned(bytes, DataType.UINT8).getByteBuffer());
    for (int slot = 0; slot < slots; slot++) {
      PtStream stream = resources.add(Torch.stream(device));
      var plan =
          resources.add(new InferencePlan(device.getDeviceId(), stream.getId(), declaration));
      var output = pinned.allocatePinned(elements, DataType.FLOAT32);
      unused.add(new Lane(stream, plan, output.getByteBuffer()));
    }
    long bytes = unused.element().plan().weightBytes();
    ByteBuffer weights = ByteBuffer.allocateDirect(Math.toIntExact(bytes));
    for (int index = 0; index < networks; index++) {
      network.write(index, weights);
      for (Lane lane : unused) lane.plan().publish(index, weights);
    }
  }

  /** 1 回の要求を何回の順伝播に分けても、出力は全て同じバッファに続けて受け取る。単位は FP32 の要素数。 */
  static int outputElements(ModelHeader header, int maxBatch) {
    int actionsPerRow = BatchPlan.Capacity.of(header.format(), 1).actions();
    int networks = header.shape().networks();
    long elements = (long) maxBatch * actionsPerRow * networks;
    if (elements > Integer.MAX_VALUE / Float.BYTES) {
      throw new IllegalArgumentException(
          "NATIVE output exceeds one byte buffer for maxBatch="
              + maxBatch
              + " and "
              + networks
              + " networks");
    }
    return (int) elements;
  }

  /**
   * 保存したモデルを GPU に読む。
   *
   * @param slots GPU で同時に計算する要求の数
   */
  static KernelDevice open(Path model, Device device, Precision precision, int maxBatch, int slots)
      throws IOException {
    if (precision != Precision.BFLOAT16) {
      throw new IllegalArgumentException(
          "NATIVE kernels require BFLOAT16; use EAGER kernels for " + precision);
    }
    var resources = new Resources();
    try (NDManager manager = Torch.cpu()) {
      return new KernelDevice(
          PrismNetwork.load(model, manager), device, maxBatch, slots, resources);
    } catch (IOException | RuntimeException | Error failure) {
      resources.closeAfter(failure);
      throw failure;
    }
  }

  @Override
  public EncodingPool encodings() {
    return encodings;
  }

  @Override
  public Work work(Encoding encoding, CompletableFuture<Void> result) {
    return new KernelWork(encoding, result);
  }

  private Lane lane(Slot slot) {
    return lanes.computeIfAbsent(slot, opened -> takeLane());
  }

  private synchronized Lane takeLane() {
    return unused.remove();
  }

  @Override
  public void close() {
    resources.close();
  }

  /** 入力の転送も計算も、スロットのストリームに出す。 */
  private final class KernelWork extends InferenceWork {

    private final Encoding encoding;

    KernelWork(Encoding encoding, CompletableFuture<Void> result) {
      super(encoding, networks, result);
      this.encoding = encoding;
    }

    @Override
    public void stage(Slot slot) {}

    @Override
    PtStream stream(Slot slot) {
      return lane(slot).stream();
    }

    @Override
    void compute(Slot slot) {
      Lane lane = lane(slot);
      ByteBuffer output = lane.output().duplicate().clear();
      for (Encoding.Part part : encoding.parts()) {
        BatchPlan plan = part.batch().plan();
        int[] counts = KernelDeclaration.counts(plan);
        lane.plan().submit(0, networks, part.batch().blob(), counts, output.slice(), 0, null);
        int values = networks * plan.count(Axis.ACTION);
        output.position(output.position() + values * Float.BYTES);
      }
    }

    @Override
    FloatBuffer scores(Slot slot) {
      return lane(slot).output().duplicate().clear().order(ByteOrder.nativeOrder()).asFloatBuffer();
    }

    @Override
    public void release(Slot slot) {}
  }
}
