package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Parameter;

/**
 * 遷移ごとに、その行のトークンを読む Attention。
 *
 * <pre>
 * q         = W_Q·N(z) + b_Q
 * [K_j V_j] = W_KV·y_j + b_KV                              行の全ての遷移が共有する
 * o         = Σ_j softmax_j((q·K_j + q·E_k[c_j])/4)·(V_j + E_v[c_j])
 * z        += W_O·o + b_O
 * </pre>
 *
 * <p>c_j は、遷移とトークン j の組のコード。E_k と E_v は FP32 で、0 で始める。Attention の中は FP32 で計算し、出力で 1 回丸める。
 */
final class TransitionAttention {

  private final int attention;
  private final int heads;
  private final double epsilon;
  private final Parameter queryNorm;
  private final Parameter query;
  private final Parameter queryBias;

  /** 局・席・牌の後に並べるイベントの RMSNorm のゲイン。イベントを読まなければ null。 */
  private final Parameter eventNorm;

  private final Parameter keyValue;
  private final Parameter keyValueBias;
  private final Parameter codeKey;
  private final Parameter codeValue;
  private final Parameter output;
  private final Parameter outputBias;

  /**
   * パラメーターを、持ち主の部品に登録する。
   *
   * @param codes コードの数
   * @param events イベントも読むなら true
   */
  TransitionAttention(Module owner, PrismShape shape, int codes, boolean events) {
    int hidden = shape.hidden();
    attention = shape.attention();
    heads = shape.heads();
    epsilon = shape.epsilon();
    queryNorm = owner.gain("queryNorm", hidden);
    query = owner.weight("query", attention, hidden);
    queryBias = owner.bias("queryBias", attention);
    eventNorm = events ? owner.gain("eventNorm", hidden) : null;
    keyValue = owner.weight("keyValue", 2L * attention, hidden);
    keyValueBias = owner.bias("keyValueBias", 2L * attention);
    codeKey = owner.zeros("codeKey", codes, attention);
    codeValue = owner.zeros("codeValue", codes, attention);
    output = owner.weight("output", hidden, attention, shape.residualScale());
    outputBias = owner.bias("outputBias", hidden);
  }

  /** ヘッドごとのクエリ [遷移, ヘッド, ヘッドの幅]（FP32）。 */
  NDArray queries(Context context, NDArray transitions) {
    NDArray normalized = context.norm(transitions, queryNorm, epsilon);
    return context
        .toFloat(context.linear(normalized, query, queryBias))
        .reshape(-1, heads, PrismShape.HEAD_WIDTH);
  }

  /**
   * 行ごとのキーとバリュー [行, トークン, 2A]（FP32）。
   *
   * @param states 局・席・牌 [行, 局・席・牌, H]
   * @param events イベント [行, 最大のイベント数, H]。無ければ null
   */
  NDArray memory(Context context, NDArray states, NDArray events) {
    NDArray tokens =
        events == null ? states : states.concat(context.norm(events, eventNorm, epsilon), 1);
    return context.toFloat(context.linear(tokens, keyValue, keyValueBias));
  }

  NDArray codeKeys(Context context) {
    return context.fp32(codeKey);
  }

  NDArray codeValues(Context context) {
    return context.fp32(codeValue);
  }

  /** コードごとの、キーとバリューの差分 [コード, 2A]（FP32）。 */
  NDArray codes(Context context) {
    return context.own(codeKeys(context).concat(codeValues(context), 1));
  }

  /**
   * 行のキーとバリューに、表の行の差分を足して読む。
   *
   * @param queries ヘッドごとのクエリ [遷移, ヘッド, キーの幅]
   * @param memory 行ごとのキーとバリュー [行, トークン, ヘッド × キーの幅 + A]
   * @param rows 遷移の行 [遷移]
   * @param table 差分の表 [表の行, memory の幅]
   * @param ids 表の行の番号 [遷移, トークン]
   */
  static NDArray attend(
      Context context, NDArray queries, NDArray memory, NDArray rows, NDArray table, NDArray ids) {
    NDManager working = context.working();
    long transitions = queries.getShape().get(0);
    // 演算は、遷移ごとに持つトークンも受け取る。1 つも持たないので 0 を渡す。
    return NDArrays.mappedGroupedIndexedScaledDotProductAttention(
        queries,
        memory,
        rows,
        table,
        ids,
        working.zeros(new Shape(transitions, 1, table.getShape().get(1)), DataType.FLOAT32),
        working.zeros(new Shape(transitions, 1), DataType.INT32),
        EncoderLayer.SCALE);
  }

  /** 読んだ値を射影し、遷移の表現に足す。 */
  NDArray residual(Context context, NDArray transitions, NDArray attended) {
    NDArray read = context.toCompute(attended.reshape(-1, attention));
    return transitions.add(context.linear(read, output, outputBias));
  }

  void writeMemory(WeightWriter out) {
    if (eventNorm != null) out.vector(eventNorm);
    out.matrix(keyValue);
    out.bias(keyValueBias);
  }

  void writeQuery(WeightWriter out) {
    out.vector(queryNorm);
    out.matrix(query);
    out.bias(queryBias);
    out.matrix(output);
    out.bias(outputBias);
  }

  void writeCodes(WeightWriter out) {
    out.vector(codeKey);
    out.vector(codeValue);
  }

  void write(WeightWriter out) {
    writeMemory(out);
    writeQuery(out);
    writeCodes(out);
  }
}
