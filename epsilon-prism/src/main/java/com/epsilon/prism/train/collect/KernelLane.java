package com.epsilon.prism.train.collect;

import ai.djl.Device;
import ai.djl.ndarray.types.DataType;
import ai.djl.pytorch.engine.PtEvent;
import ai.djl.pytorch.engine.PtNDManager;
import ai.djl.pytorch.engine.PtStream;
import com.epsilon.agent.observe.Observation;
import com.epsilon.prism.Resources;
import com.epsilon.prism.input.BatchPlan;
import com.epsilon.prism.input.HostBatch;
import com.epsilon.prism.input.InputBlob.Axis;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.Tokenizer;
import com.epsilon.prism.kernel.InferencePlan;
import com.epsilon.prism.model.KernelDeclaration;
import com.epsilon.prism.model.ModelHeader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.List;
import java.util.concurrent.locks.LockSupport;
import java.util.stream.IntStream;

/**
 * 1 本のストリームで 1 つの方策を計算する。窓口を 2 つ持ち、片方の計算ともう片方の入力の符号化を重ねる。
 * ストリームは方策を載せ替える 2 つの計画で共有する。
 */
final class KernelLane {
  private static final int CHUNK = 32;
  private static final long POLL_NANOS = 50_000;

  private final PtStream stream;
  private final InferencePlan plan;
  private final BatchPlan.Capacity capacity;
  private final List<Port> ports;
  private final ThreadLocal<Encoder> encoders;

  private record Encoder(Observation view, Tokenizer tokenizer) {}

  KernelLane(
      Device device,
      PtStream stream,
      ModelHeader header,
      int rows,
      PtNDManager pinned,
      Resources resources) {
    this.stream = stream;
    var format = header.format();
    capacity = BatchPlan.Capacity.of(format, rows);
    encoders =
        ThreadLocal.withInitial(
            () -> new Encoder(new Observation(format.variant()), new Tokenizer(format)));
    ports = List.of(new Port(format, pinned, resources), new Port(format, pinned, resources));
    plan =
        resources.add(
            new InferencePlan(
                device.getDeviceId(), stream.getId(), KernelDeclaration.of(header, capacity)));
  }

  int weightBytes() {
    return Math.toIntExact(plan.weightBytes());
  }

  /** この計画で進行中の対局が無い間だけ呼ぶ。 */
  void publish(int network, ByteBuffer weights) {
    synchronized (stream) {
      plan.publish(network, weights);
    }
  }

  List<Inference> ports(int network) {
    return ports.stream()
        .<Inference>map(
            port ->
                (words, learners, projection, answers) ->
                    port.infer(network, words, learners, projection, answers))
        .toList();
  }

  /** 入力を書き始めてから答えを写し終えるまで、1 つの要求が専有する。 */
  private final class Port {
    private final Observation view;
    private final HostBatch host;
    private final ByteBuffer output;
    private final FloatBuffer values;
    private final PtEvent ready;
    private int[] original = new int[capacity.rows()];

    Port(InputFormat format, PtNDManager pinned, Resources resources) {
      view = new Observation(format.variant());
      var input = pinned.allocatePinned(BatchPlan.maxBytes(format, capacity), DataType.UINT8);
      host = new HostBatch(format, capacity, input.getByteBuffer());
      int elements = Math.multiplyExact(capacity.actions(), 1 + InferencePlan.HIDDEN);
      output = pinned.allocatePinned(elements, DataType.FLOAT32).getByteBuffer();
      values = output.order(ByteOrder.nativeOrder()).asFloatBuffer();
      ready = resources.add(stream.newEvent());
    }

    synchronized void infer(
        int network, long[][] words, boolean[] learners, Projection projection, Answers answers) {
      answers.clear(words.length);
      if (original.length < words.length) original = new int[words.length];
      int active = 0;
      int tail = words.length;
      for (int row = 0; row < words.length; row++) {
        if (learners[row]) original[active++] = row;
        else original[--tail] = row;
      }
      for (int from = 0; from < words.length; ) {
        var batch = encode(words, from);
        int actions = batch.count(Axis.ACTION);
        int detailed = Math.clamp(active - from, 0, batch.rows());
        int requested = detailed == batch.rows() ? actions : batch.firstAction(detailed);
        submit(network, batch, requested, projection);
        while (!ready.isComplete()) LockSupport.parkNanos(POLL_NANOS);
        int width = projection == null ? InferencePlan.HIDDEN : InferencePlan.PROJECTED;
        for (int row = 0; row < batch.rows(); row++) {
          int first = batch.firstAction(row);
          int own = row < detailed ? width : 0;
          answers.put(
              original[from + row], batch.actions(row), values, first, actions + first * own, own);
        }
        from += batch.rows();
      }
    }

    private BatchPlan encode(long[][] words, int from) {
      var batch = host.plan();
      batch.clear();
      for (int i = from; i < words.length && batch.rows() < capacity.rows(); i++) {
        if (batch.add(view.bind(words[original[i]], 0)) < 0) break;
      }
      if (batch.rows() == 0) throw new IllegalStateException("Observation exceeds " + capacity);
      batch.seal();
      // 先に配置を確定し、同じバッファの互いに重ならない範囲へ書く。
      IntStream.range(0, Math.ceilDiv(batch.rows(), CHUNK))
          .parallel()
          .forEach(
              chunk -> {
                var encoder = encoders.get();
                int end = Math.min(batch.rows(), (chunk + 1) * CHUNK);
                for (int i = chunk * CHUNK; i < end; i++) {
                  var row = encoder.view.bind(words[original[from + i]], 0);
                  encoder.tokenizer.write(row, host, i);
                }
              });
      return batch;
    }

    private void submit(int network, BatchPlan batch, int actions, Projection projection) {
      synchronized (stream) {
        try (var scope = stream.openScope()) {
          plan.submit(
              network,
              1,
              host.blob(),
              KernelDeclaration.counts(batch),
              output,
              actions,
              projection == null || actions == 0 ? null : projection.packed);
          ready.record();
        }
      }
    }
  }
}
