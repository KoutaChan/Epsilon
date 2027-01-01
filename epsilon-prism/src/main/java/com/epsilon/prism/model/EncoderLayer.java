package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Parameter;
import com.epsilon.prism.input.InputFormat;
import java.util.function.IntUnaryOperator;

/**
 * 幹の 1 層。x += Attn(N(x))、x += FFN(N(x)) と更新する。
 *
 * <p>Attention のロジットは q·k/4 に、トークンの組の関係（{@link RelationCodes}）ごとに学ぶバイアスを足したもの。Attention の中は FP32 で計算し、
 * 出力で 1 回だけ丸める。キーとバリューは全てのトークンから作り、クエリは先頭から続く、更新するトークンだけから作る。
 */
public final class EncoderLayer extends Module {

  /** Attention のロジットに掛ける倍率。 */
  public static final double SCALE = 1 / Math.sqrt(PrismShape.HEAD_WIDTH);

  /** 更新する、先頭から続くトークンの数。イベントも更新するなら 0。 */
  private final int queries;

  private final int attention;
  private final int heads;
  private final double epsilon;
  private final Parameter attentionNorm;
  private final Parameter qkv;
  private final Parameter qkvBias;
  private final Parameter relation;
  private final Parameter output;
  private final Parameter outputBias;

  /** 局と席の FFN。牌の FFN が無ければ、全てのトークンが通る。 */
  private final FeedForward ffn;

  /** 牌だけの FFN。無ければ null。 */
  private final FeedForward tileFfn;

  /** 局と席のトークンの数。 */
  private final int contextTokens;

  private EncoderLayer(
      PrismShape shape, InputFormat format, boolean events, int contextFfn, int tileFfn) {
    queries = events ? 0 : format.fixedTokens();
    contextTokens = TokenType.TILE.first(format);
    int hidden = shape.hidden();
    attention = shape.attention();
    heads = shape.heads();
    epsilon = shape.epsilon();
    attentionNorm = gain("attentionNorm", hidden);
    qkv = weight("qkv", 3L * attention, hidden);
    qkvBias = bias("qkvBias", 3L * attention);
    relation = zeros("relation", RelationCodes.ROWS, heads);
    output = weight("output", hidden, attention, shape.residualScale());
    outputBias = bias("outputBias", hidden);
    if (tileFfn == 0) {
      ffn = feedForward("ffnNorm", "up", "down", contextFfn, shape);
      this.tileFfn = null;
    } else {
      ffn = feedForward("contextNorm", "contextUp", "contextDown", contextFfn, shape);
      this.tileFfn = feedForward("tileNorm", "tileUp", "tileDown", tileFfn, shape);
    }
  }

  /** 全てのトークンを更新する層。 */
  static EncoderLayer allTokens(PrismShape shape, InputFormat format, int ffn) {
    return new EncoderLayer(shape, format, true, ffn, 0);
  }

  /** 局・席・牌だけを更新し、イベントはキーとバリューとして読む層。 */
  static EncoderLayer fixedTokens(PrismShape shape, InputFormat format, int ffn) {
    return new EncoderLayer(shape, format, false, ffn, 0);
  }

  /** 局・席・牌だけを更新し、局・席と牌が別々の FFN を通る層。 */
  static EncoderLayer fixedTokens(
      PrismShape shape, InputFormat format, int contextFfn, int tileFfn) {
    return new EncoderLayer(shape, format, false, contextFfn, tileFfn);
  }

  /**
   * トークンを更新する。
   *
   * @param tokens 全てのトークン [行, S, H]（計算の型）
   * @return 全てのトークン [行, S, H]。更新しないトークンは入力のまま
   */
  NDArray forward(Context context, NetworkInputs inputs, NDArray tokens) {
    int updated = queries == 0 ? inputs.index().tokens() : queries;
    NDArray codes = inputs.relationCodes(updated);
    return context.scoped(
        scope -> {
          NDArray attended = attend(scope, tokens, inputs.index().tokenMask(), codes, updated);
          NDArray residual = Context.span(tokens, 0, updated).add(attended);
          return Context.replace(tokens, 0, updated, transform(scope, residual));
        },
        tokens);
  }

  private NDArray transform(Context context, NDArray residual) {
    if (tileFfn == null) return ffn.add(context, residual);
    NDArray seats = ffn.add(context, Context.span(residual, 0, contextTokens));
    NDArray tiles = tileFfn.add(context, Context.span(residual, contextTokens, queries));
    return seats.concat(tiles, 1);
  }

  /** Attention の出力 [行, updated, H]。 */
  private NDArray attend(
      Context context, NDArray tokens, NDArray mask, NDArray codes, int updated) {
    NDArray normalized = context.norm(tokens, attentionNorm, epsilon);
    NDArray query =
        context.linear(Context.span(normalized, 0, updated), qkv, qkvBias, 0, attention);
    NDArray keyValue = context.linear(normalized, qkv, qkvBias, attention, 3L * attention);
    // 演算は、関係ごとにバリューへ足す差分の列も受け取る。この層は持たないので 0 を渡す。
    NDArray values =
        context.working().zeros(new Shape(RelationCodes.ROWS, attention), DataType.FLOAT32);
    NDArray attended =
        NDArrays.packedRelationScaledDotProductAttention(
            query,
            keyValue,
            mask,
            codes,
            context.own(context.fp32(relation).concat(values, 1)),
            heads,
            RelationCodes.ENTRIES,
            SCALE);
    return context.linear(attended, output, outputBias);
  }

  /** 埋め込みに折り込む、キーとバリューの射影。 */
  Fold foldKeyValues() {
    return fold(attention, 3 * attention, row -> row - attention);
  }

  /** 埋め込みに折り込む、クエリ・キー・バリューの射影。列は、2 つのヘッドごとに Q・K・V を並べる。 */
  Fold foldProjection() {
    int pair = 2 * PrismShape.HEAD_WIDTH;
    return fold(
        0,
        3 * attention,
        row -> {
          int column = row % attention;
          return (column / pair * 3 + row / attention) * pair + column % pair;
        });
  }

  /** 射影の行 from から to までを、column が返す列に置く。 */
  private Fold fold(int from, int to, IntUnaryOperator column) {
    float[] gain = WeightWriter.values(attentionNorm);
    float[] weight = WeightWriter.rounded(qkv);
    float[] shift = WeightWriter.rounded(qkvBias);
    int width = to - from;
    var matrix = new double[gain.length * width];
    var bias = new float[width];
    for (int row = from; row < to; row++) {
      int at = column.applyAsInt(row);
      bias[at] = shift[row];
      for (int h = 0; h < gain.length; h++) {
        matrix[h * width + at] = (double) gain[h] * weight[row * gain.length + h];
      }
    }
    return new Fold(matrix, bias);
  }

  /**
   * カーネルが読む重みを書く。
   *
   * @param folded Attention の射影を埋め込みに折り込んだなら true。射影は書かない
   */
  void write(WeightWriter out, boolean folded) {
    out.vector(relation);
    if (!folded) {
      out.vector(attentionNorm);
      out.matrix(qkv);
      out.bias(qkvBias);
    }
    out.matrix(output);
    out.bias(outputBias);
    ffn.write(out);
    if (tileFfn != null) tileFfn.write(out);
  }
}
