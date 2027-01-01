package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Parameter;
import com.epsilon.agent.checkpoint.CheckpointFiles;
import com.epsilon.agent.runtime.Precision;
import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;
import java.util.function.Function;

/**
 * 保存して対局に使う、PRISM の 1 つのモデル。手ごとの価値を出す。
 *
 * <p>同じ形のネットワークを並べたモデルでは、手の価値は {@link #networks} 本の価値の平均になる。1 本ずつの価値も計算できる。
 *
 * <p>計算の型が BF16 のときは、線形層と RMSNorm の出力・残差・SiLU・Attention の出力を BF16 に 1 回ずつ丸める。Attention の中と、価値を出す頭は
 * FP32 で計算する。
 */
public abstract sealed class PrismNetwork extends Module permits ComposedNetwork, ParallelNetwork {

  private final ModelHeader header;

  PrismNetwork(ModelHeader header) {
    this.header = header;
  }

  /** パラメーターの値を持たないネットワークを組む。 */
  public static PrismNetwork of(ModelHeader header) {
    return switch (header.shape()) {
      case PrismShape.Composed composed -> new ComposedNetwork(header, composed);
      case PrismShape.V4 v4 -> new ParallelNetwork(header, v4);
    };
  }

  /**
   * 保存したモデルを、FP32 で読む。
   *
   * @param directory 保存したディレクトリ
   * @param manager パラメーターを付けるマネージャー
   * @throws IOException 読めないとき、または重みが model.json の形と合わないとき
   */
  public static PrismNetwork load(Path directory, NDManager manager) throws IOException {
    PrismNetwork network = of(ModelHeader.read(directory));
    Map<String, Shape> declared = new HashMap<>();
    for (var named : network.getParameters()) {
      declared.put(named.getKey(), named.getValue().getShape());
    }
    network.freezeParameters(true);
    try (var scope = manager.newSubManager()) {
      network.read(directory, scope);
      network.checkWeights(directory, declared);
      for (Parameter parameter : network.getParameters().values()) {
        parameter.getArray().attach(manager);
      }
      return network;
    } catch (EOFException truncated) {
      throw new IOException("Truncated weights in " + directory.resolve("weights.bin"), truncated);
    }
  }

  /** 読み込みは名前だけを照合するので、形は宣言と比べる。 */
  private void checkWeights(Path directory, Map<String, Shape> declared) throws IOException {
    for (var named : getParameters()) {
      String name = named.getKey();
      Parameter parameter = named.getValue();
      if (!parameter.getShape().equals(declared.get(name))) {
        throw new IOException(
            "Weight "
                + name
                + " has shape "
                + parameter.getShape()
                + ", expected "
                + declared.get(name)
                + ": "
                + directory);
      }
      DataType type = parameter.getArray().getDataType();
      if (!type.isFloating()) {
        throw new IOException(
            "Expected floating-point weight " + name + ", got " + type + ": " + directory);
      }
      parameter.castArray(DataType.FLOAT32);
      requireFinite(directory, name, parameter.getArray());
    }
  }

  /** 実際に保存または計算する型で、絶対値の最大値に NaN と無限大が伝わることを利用する。 */
  private static void requireFinite(Path directory, String name, NDArray weight)
      throws IOException {
    try (var magnitude = weight.abs();
        var maximum = magnitude.max();
        var value = maximum.toType(DataType.FLOAT32, true)) {
      if (!Float.isFinite(value.getFloat())) {
        throw new IOException("Non-finite weight " + name + ": " + directory);
      }
    }
  }

  /** 保存したファイルから、宣言した名前の順にパラメーターを読む。 */
  abstract void read(Path directory, NDManager manager) throws IOException;

  public ModelHeader header() {
    return header;
  }

  /** 並べたネットワークの数。 */
  public final int networks() {
    return header.shape().networks();
  }

  /** 1 本のネットワークの、手の価値 [手]（FP32）。 */
  abstract NDArray forward(Context context, NetworkInputs inputs, int network);

  /**
   * 並べたうちの 1 本のネットワークで、手の価値を計算する。
   *
   * @param inputs 入力。途中の配列も、入力と同じマネージャーに付く
   * @param network ネットワークの番号
   * @param precision 計算の型
   * @return バッチの手の順の価値 [手]（FP32）
   * @throws IllegalArgumentException 入力の形式が違うとき
   */
  public final NDArray scores(NetworkInputs inputs, int network, Precision precision) {
    if (inputs.format() != header.format()) {
      throw new IllegalArgumentException(
          "The network reads " + header.format() + ", not " + inputs.format());
    }
    return forward(new Context(inputs.manager(), precision.compute()), inputs, network);
  }

  /**
   * ネットワーク 1 本の重みを、カーネルが読む並びで書く。
   *
   * @param network ネットワークの番号
   * @param target 書く所。カーネルが読む大きさちょうどのバッファ
   */
  public final void write(int network, ByteBuffer target) {
    var out = new WeightWriter(target);
    write(network, out);
    out.finish();
  }

  abstract void write(int network, WeightWriter out);

  /**
   * 重みを FP16 で、model.json と一緒に新しいディレクトリへ書く。
   *
   * @param directory 書く先。まだ無いこと
   * @throws IOException 書けないとき、または書く先が既にあるとき
   */
  public final void save(Path directory) throws IOException {
    var parameters = getParameters();
    try (NDManager scope = parameters.valueAt(0).getArray().getManager().newSubManager()) {
      write(
          directory,
          header,
          scope,
          name -> {
            NDArray copy = parameters.get(name).getArray().toType(DataType.FLOAT16, true);
            copy.attach(scope);
            return copy;
          });
    }
  }

  /**
   * 名前から引いた値を重みにして、新しいディレクトリへ書く。
   *
   * @param scope 重みを一時的に付けるマネージャー
   * @param values パラメーターの名前から、書く値を引く関数
   */
  static void write(
      Path directory, ModelHeader header, NDManager scope, Function<String, NDArray> values)
      throws IOException {
    PrismNetwork copy = of(header);
    copy.freezeParameters(true);
    for (var named : copy.getParameters()) {
      named.getValue().setInitializer((manager, shape, type) -> values.apply(named.getKey()));
    }
    copy.initialize(scope, DataType.FLOAT16);
    for (var named : copy.getParameters()) {
      requireFinite(directory, named.getKey(), named.getValue().getArray());
    }
    CheckpointFiles.write(directory, copy, header.json());
  }
}
