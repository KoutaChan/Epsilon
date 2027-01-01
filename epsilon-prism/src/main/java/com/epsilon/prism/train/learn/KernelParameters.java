package com.epsilon.prism.train.learn;

import static com.epsilon.prism.kernel.TrainingKernels.Element.BFLOAT16;
import static com.epsilon.prism.kernel.TrainingKernels.Element.FLOAT32;

import ai.djl.ndarray.NDArray;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.model.BoardMix;
import com.epsilon.prism.model.PrismShape;
import com.epsilon.prism.model.RiverReader;
import com.epsilon.prism.model.TileNeighborhood;
import com.epsilon.prism.model.TokenType;
import com.epsilon.prism.model.TransitionNetwork;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.LongStream;

/** 重みの番地の列。入力の平均を測る歩では、その書き先も渡す。 */
record KernelParameters(long[] trunk, long[] transitions, long[] heads) {
  private static final int MAX_LAYERS = 4;
  private static final int MAX_BOARDS = TransitionNetwork.ENTRY_BOARDS + MAX_LAYERS;

  static KernelParameters of(
      PrismShape.V4 shape,
      InputFormat format,
      Parameters parameters,
      FlatParameters flat,
      List<AxisLayout.Slot> slots,
      NDArray measured,
      Addresses addresses) {
    var fields = new Fields(parameters, flat, slots, measured, addresses);
    return new KernelParameters(trunk(fields, shape), transitions(fields, format), heads(fields));
  }

  private static long[] trunk(Fields f, PrismShape.V4 shape) {
    for (var type : TokenType.values()) {
      f.linear("embedding.project" + type.suffix());
      f.array("embedding.table" + type.suffix());
    }
    int boards = TransitionNetwork.ENTRY_BOARDS + shape.depth();
    for (int i = 0; i < boards; i++) {
      String board = "board" + i + ".";
      f.board(board + "down", 1, shape.hidden());
      f.board(board + "mix", TileNeighborhood.COUNT, BoardMix.CHANNELS);
      f.board(board + "up", 1, BoardMix.CHANNELS);
      f.array(board + "norm");
    }
    f.skip(11 * (MAX_BOARDS - boards));
    for (int i = 0; i < shape.depth(); i++) {
      String layer = "encoder" + i + ".";
      f.linear(layer + "qkv");
      f.linear(layer + "output");
      f.linear(layer + "up");
      f.linear(layer + "down");
      f.center(layer + "qkv", shape.hidden());
      f.array(layer + "attentionNorm");
      f.array(layer + "relation");
      f.array(layer + "ffnNorm");
    }
    f.skip(31 * (MAX_LAYERS - shape.depth()));
    f.array("finalNorm.gain");
    for (String name :
        List.of("entry", "shared", "seat", "round", "tileOutput", "seatOutput", "near")) {
      f.linear("river." + name);
    }
    for (String name : List.of("eventNorm", "tileNorm", "seatNorm", "roundNorm")) {
      f.array("river." + name);
    }
    return f.finish();
  }

  private static long[] transitions(Fields f, InputFormat format) {
    for (String name :
        List.of("project", "tileEntry", "query", "keyValue", "output", "up", "down")) {
      f.linear("candidate." + name);
    }
    for (String name : List.of("query", "keyValue", "output")) f.linear("reread." + name);
    for (String name : List.of("table", "queryNorm", "codeKey", "codeValue")) {
      f.array("candidate." + name);
    }
    // 区分の表だけは、全ての行を連続した 1 枚の表として読む。
    var slots = format.candidateCodes().slots();
    f.array("segments." + slots.getFirst().parameter());
    f.array("candidate.ffnNorm");
    f.array("reread.queryNorm");
    f.array("reread.codeKey");
    f.array("reread.codeValue");
    for (String name : List.of("up", "state", "seat", "down")) f.linear("product." + name);
    f.array("product.norm");
    for (String name : List.of("board", "seat", "output")) f.linear("riverCost." + name);
    return f.finish();
  }

  private static long[] heads(Fields f) {
    f.linear("discardValue.hidden");
    f.linear("gates.hidden");
    f.linear("placement.hidden");
    f.linear("finish.own");
    for (String name : List.of("norm", "output", "exact", "residual", "residualExact")) {
      f.array("discardValue." + name);
    }
    for (String name :
        List.of(
            "norm",
            "kindOffset",
            "exactProjection",
            "output",
            "outputBias",
            "exactOutput",
            "residual",
            "residualBias",
            "residualExact")) {
      f.array("gates." + name);
    }
    f.array("placement.projection");
    f.array("placement.offset");
    f.array("finish.norm");
    return f.finish();
  }

  /** FP32 の値と勾配は同じ位置。線形層の行列は BF16 の写しから読む。 */
  private static final class Fields {
    private final Parameters parameters;
    private final FlatParameters flat;
    private final Addresses addresses;
    private final long values;
    private final long gradients;
    private final Map<String, Long> centers = new HashMap<>();
    private LongStream.Builder out = LongStream.builder();

    Fields(
        Parameters parameters,
        FlatParameters flat,
        List<AxisLayout.Slot> slots,
        NDArray measured,
        Addresses addresses) {
      this.parameters = parameters;
      this.flat = flat;
      this.addresses = addresses;
      values = addresses.of(flat.weights, FLOAT32);
      gradients = addresses.of(flat.gradients, FLOAT32);
      if (measured != null) {
        long at = addresses.of(measured, FLOAT32);
        for (var slot : slots) {
          if (slot.offset() < 0) continue;
          centers.put(slot.name(), at);
          at += (long) slot.inputs() * slot.columns() * Float.BYTES;
        }
      }
    }

    private void center(String name, int from) {
      var at = centers.get(name);
      out.add(at == null ? 0 : at + (long) from * Float.BYTES);
    }

    private void array(String name) {
      long offset = (long) parameters.get(name).start() * Float.BYTES;
      out.add(values + offset).add(gradients + offset);
    }

    private void copies(NDArray[] matrices) {
      for (var matrix : matrices) out.add(addresses.of(matrix, BFLOAT16));
    }

    private void board(String name, int groups, int columns) {
      var tensor = parameters.get(name);
      int lead = name.endsWith(".down") ? BoardMix.CHANNELS - (int) tensor.shape().get(0) : 0;
      copies(flat.arrange(tensor, groups, List.of(columns), lead));
      out.add(gradients + (long) tensor.start() * Float.BYTES);
    }

    private void linear(String name) {
      var tensor = parameters.get(name);
      if (name.equals("river.near")) {
        copies(
            flat.arrange(
                tensor, TileNeighborhood.COUNT, List.of(RiverReader.EVENT, RiverReader.TILE), 0));
      } else {
        copies(flat.arrange(tensor));
      }
      // tileEntry と project の和に対してバイアスは 1 度だけ足す。入力の平均は両方で測る。
      var bias = name.equals("candidate.tileEntry") ? null : parameters.biasOf(tensor);
      out.add(bias == null ? 0 : values + (long) bias.start() * Float.BYTES);
      out.add(gradients + (long) tensor.start() * Float.BYTES);
      out.add(bias == null ? 0 : gradients + (long) bias.start() * Float.BYTES);
      center(name, 0);
    }

    private void skip(int count) {
      for (int i = 0; i < count; i++) out.add(0);
    }

    private long[] finish() {
      var result = out.build().toArray();
      out = LongStream.builder();
      return result;
    }
  }
}
