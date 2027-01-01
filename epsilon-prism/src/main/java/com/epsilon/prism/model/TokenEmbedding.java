package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.nn.Parameter;
import com.epsilon.prism.input.InputFormat;
import java.util.EnumMap;
import java.util.Map;
import java.util.Set;

/**
 * トークンの埋め込み。型（{@link TokenType}）ごとに、フィールドの小さな埋め込みと 2 値と数値を {@link FieldPack} で並べ、型ごとの線形層で幅 H にする。
 *
 * <p>パラメーターは型ごとに table?・project?・project?Bias で、? は {@link TokenType#suffix()}。
 */
final class TokenEmbedding extends Module {

  private record Layer(FieldPack pack, Parameter table, Parameter project, Parameter bias) {}

  private final InputFormat format;
  private final int hidden;
  private final Map<TokenType, Layer> layers = new EnumMap<>(TokenType.class);

  TokenEmbedding(PrismShape shape, InputFormat format) {
    this.format = format;
    hidden = shape.hidden();
    for (TokenType type : TokenType.values()) {
      FieldPack pack = type.pack(format);
      String project = "project" + type.suffix();
      layers.put(
          type,
          new Layer(
              pack,
              table("table" + type.suffix(), pack.tableRows(), type.dimension()),
              weight(project, hidden, type.inputWidth(format)),
              bias(project + "Bias", hidden)));
    }
  }

  /** 局・席・牌の後に行のイベントを並べたトークン [行, S, H]（計算の型）。イベントの無い位置は 0。 */
  NDArray forward(Context context, NetworkInputs inputs) {
    BatchIndex index = inputs.index();
    NDList parts = new NDList();
    for (TokenType type : TokenType.values()) {
      if (type == TokenType.EVENT) {
        if (index.maxEvents() > 0) parts.add(index.pad(embed(context, inputs, type)));
      } else {
        parts.add(embed(context, inputs, type).reshape(index.rows(), type.perRow(format), hidden));
      }
    }
    return NDArrays.concat(parts, 1);
  }

  /**
   * カーネルが読む表を、種類の順に書く。
   *
   * @param fold 最初の Attention の射影
   * @param folded 射影を折り込む種類
   */
  void write(WeightWriter out, Fold fold, Set<TokenType> folded) {
    for (TokenType type : TokenType.values()) {
      Layer layer = layers.get(type);
      EmbeddingTables.of(format, type)
          .write(
              out,
              layer.table(),
              layer.project(),
              layer.bias(),
              folded.contains(type) ? fold : null);
    }
  }

  private NDArray embed(Context context, NetworkInputs inputs, TokenType type) {
    NDArray category = inputs.get(type.category());
    NDArray scalar = type.scalar() == null ? null : inputs.get(type.scalar());
    Layer layer = layers.get(type);
    FieldPack.Columns columns = inputs.index().columns(layer.pack());
    return context.scoped(
        scope -> {
          NDArray table = scope.value(layer.table());
          NDArray packed =
              scalar == null
                  ? layer.pack().pack(category, columns, table)
                  : layer.pack().pack(category, columns, table, scope.toCompute(scalar));
          return scope.linear(packed, layer.project(), layer.bias());
        },
        category,
        scalar);
  }
}
