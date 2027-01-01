package com.epsilon.prism.train.learn;

import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Block;
import ai.djl.nn.Parameter;
import com.epsilon.base.torch.Torch;
import com.epsilon.mahjong.util.SeedMixer;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.model.BoardMix;
import com.epsilon.prism.model.ModelHeader;
import com.epsilon.prism.model.PrismNetwork;
import com.epsilon.prism.model.PrismShape;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

/** 登録したパラメーターの道と、重みを並べた列での位置。打つ価値だけは別の列に持つ。 */
final class Parameters {
  private static final ValueLayout VALUE = new ValueLayout();

  /** 2 本目からの初期値の、乱数の種の区別。 */
  private static final long NETWORK = 0x4d42;

  record Tensor(String name, Shape shape, int start) {
    int size() {
      return Math.toIntExact(shape.size());
    }

    String bias() {
      return switch (name) {
        case "placement.hidden" -> "placement.bias";
        case "candidate.tileEntry" -> "candidate.projectBias";
        default -> name + "Bias";
      };
    }
  }

  record Weights(float[] main, float[] value) {}

  private final Map<String, Tensor> tensors = new LinkedHashMap<>();
  private final InputFormat format;
  private final PrismShape.V4 shape;
  private final int size;

  Parameters(PrismShape.V4 shape, InputFormat format) {
    this.shape = shape;
    this.format = format;
    int at = 0;
    // BF16 を 8 要素ずつ読む行列の先頭を 16 バイト境界にそろえるため、端数のある列を後ろへ送る。
    var entries = new ArrayList<>(named(new TrainingModel(shape, format)).entrySet());
    entries.sort(Comparator.comparing(e -> e.getValue().getShape().size() % 8 != 0));
    for (var entry : entries) {
      var name = entry.getKey();
      if (name.startsWith("value.")) continue;
      var tensor = new Tensor(name, entry.getValue().getShape(), at);
      tensors.put(name, tensor);
      at += tensor.size();
    }
    size = at;
  }

  /** 先頭の子ブロックは配布する 1 本。その下は DJL の自動の番号を除いた名前で引く。 */
  static Map<String, Parameter> named(TrainingModel model) {
    var named = new LinkedHashMap<String, Parameter>();
    for (var child : model.getChildren()) {
      var block = child.getValue();
      String name = child.getKey().replaceFirst("^\\d+", "");
      collect(block, block == model.network ? "" : name + ".", named);
    }
    return named;
  }

  private static void collect(Block block, String prefix, Map<String, Parameter> named) {
    for (var entry : block.getParameters()) {
      String name = entry.getKey().replaceFirst("^\\d+", "").replace('_', '.');
      named.put(prefix + name, entry.getValue());
    }
  }

  int size() {
    return size;
  }

  Iterable<Tensor> tensors() {
    return tensors.values();
  }

  Tensor biasOf(Tensor tensor) {
    return tensors.get(tensor.bias());
  }

  Tensor get(String name) {
    var tensor = tensors.get(name);
    if (tensor == null) throw new IllegalArgumentException("Unknown parameter " + name);
    return tensor;
  }

  Weights initial(long seed, int network) {
    try (var cpu = Torch.cpu()) {
      var model = new TrainingModel(shape, format);
      model.freezeParameters(true);
      model.initialize(cpu, network == 0 ? seed : SeedMixer.derive(seed, NETWORK, network));
      return pack(model, p -> p.getArray().toFloatArray());
    }
  }

  Weights pack(TrainingModel model, Function<Parameter, float[]> read) {
    var main = new float[size];
    var value = new float[ValueLayout.SIZE];
    named(model)
        .forEach(
            (name, parameter) -> {
              var data = read.apply(parameter);
              if (name.startsWith("value.")) VALUE.pack(name, data, value);
              else System.arraycopy(data, 0, main, get(name).start(), data.length);
            });
    return new Weights(main, value);
  }

  /** 配布するネットワークのパラメーターだけを、対応する列から FP32 で取り出す。 */
  PrismNetwork model(NDManager cpu, ModelHeader header, List<Weights> weights) {
    var model = PrismNetwork.of(header);
    model.freezeParameters(true);
    int k = 0;
    for (var child : model.getChildren().values()) {
      var named = new LinkedHashMap<String, Parameter>();
      collect(child, "", named);
      var source = weights.get(k++);
      named.forEach(
          (name, parameter) ->
              parameter.setInitializer(
                  (manager, dimensions, type) -> {
                    float[] data = new float[Math.toIntExact(dimensions.size())];
                    if (name.startsWith("value.")) VALUE.unpack(name, source.value(), data);
                    else System.arraycopy(source.main(), get(name).start(), data, 0, data.length);
                    return manager.create(data, dimensions);
                  }));
    }
    model.initialize(cpu, DataType.FLOAT32);
    return model;
  }

  void write(Path directory, ModelHeader header, List<Weights> weights) throws IOException {
    try (var cpu = Torch.cpu()) {
      for (var network : weights) {
        StateColumn.WEIGHTS.check(network.main());
        StateColumn.VALUE_WEIGHTS.check(network.value());
      }
      model(cpu, header, weights).save(directory);
    }
  }

  /** 1 行列を 1 つの学習率で進める。盤の和の列ごとの倍率は主軸へ回す前と戻した後に掛ける。 */
  List<AxisLayout.Slot> slots() {
    var slots = new ArrayList<AxisLayout.Slot>();
    var mix = BoardMix.mixScales(format.tileTokens());
    for (var tensor : tensors.values()) {
      if (tensor.shape().dimension() != 2) continue;
      int rows = Math.toIntExact(tensor.shape().get(0));
      int columns = Math.toIntExact(tensor.shape().get(1));
      if (!AxisLayout.turns(rows, columns)) continue;
      var bias = biasOf(tensor);
      slots.add(
          new AxisLayout.Slot(
              tensor.name(),
              tensor.start(),
              rows,
              columns,
              bias == null ? -1 : bias.start(),
              tensor.name().endsWith(".mix") ? mix : null));
    }
    return slots;
  }

  float[] rates(UpdateSettings.Rates rates) {
    var values = new float[size];
    for (var t : tensors.values()) {
      Arrays.fill(values, t.start(), t.start() + t.size(), (float) rate(t.name(), rates));
    }
    return values;
  }

  static double rate(String name, UpdateSettings.Rates rates) {
    int separator = name.indexOf('.');
    String block = name.substring(0, separator);
    String part = name.substring(separator + 1);
    double base =
        switch (block) {
          case "placement", "finish", "gates", "discardValue" -> rates.ranks();
          case "candidate", "segments", "reread", "product", "riverCost" -> rates.candidate();
          case "value" -> rates.actor();
          default -> rates.trunk();
        };
    double factor = 1;
    if (part.endsWith("Bias") || part.equals("bias")) factor = rates.bias();
    else if (part.startsWith("table")) factor = rates.table();
    if (block.startsWith("encoder")) {
      boolean ffn = part.startsWith("ffn") || part.startsWith("up") || part.startsWith("down");
      factor *= ffn ? rates.ffn() : rates.attention();
    }
    return base * factor;
  }
}
