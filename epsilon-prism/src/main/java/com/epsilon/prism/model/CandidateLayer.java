package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.types.DataType;
import ai.djl.nn.Parameter;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputFormat;

/**
 * 遷移の表現を作る層。遷移の入力と、捨てる牌の状態から始め、局・席・牌を読む Attention と FFN を通す。遷移どうしは参照しない。
 *
 * <pre>
 * z0 = W_X·x_t + b_X + W_E·y[τ(t)]      τ(t) は捨てる牌。牌が無ければ項も無い
 * z1 = z0 + Attn(z0, y)
 * z  = z1 + FFN(z1)
 * </pre>
 */
final class CandidateLayer extends Module {

  /** 遷移のフィールドの埋め込みの次元。 */
  private static final int DIMENSION = 8;

  private final int fixedTokens;
  private final int firstTile;
  private final FieldPack pack;
  private final Parameter table;
  private final Parameter project;
  private final Parameter projectBias;
  private final Parameter tileEntry;
  private final TransitionAttention attention;
  private final FeedForward ffn;

  CandidateLayer(PrismShape shape, InputFormat format) {
    fixedTokens = format.fixedTokens();
    firstTile = TokenType.TILE.first(format);
    pack = FieldPack.of(format).transition();
    int hidden = shape.hidden();
    int scalars = format.width(Tensor.TRANSITION_SCALAR) + format.width(Tensor.DISCARD_EXACT);
    table = table("table", pack.tableRows(), DIMENSION);
    project = weight("project", hidden, pack.inputWidth(DIMENSION, scalars));
    projectBias = bias("projectBias", hidden);
    tileEntry = weight("tileEntry", hidden, hidden);
    attention = new TransitionAttention(this, shape, format.keys().codes(), false);
    ffn = feedForward("ffnNorm", "up", "down", shape.candidate(), shape);
  }

  /**
   * 遷移の表現を作る。
   *
   * @param states 幹の出力の局・席・牌 [行, 局・席・牌, H]（計算の型）
   * @param segments キーとバリューに足す、区分ごとの表。無ければ null
   * @param added FFN の前に足す値 [遷移, H]。無ければ null
   * @return 遷移の表現 [遷移, H]（計算の型）
   */
  NDArray forward(
      Context context,
      NetworkInputs inputs,
      NDArray states,
      CandidateSegments segments,
      NDArray added) {
    NDArray category = inputs.get(Tensor.TRANSITION_CATEGORY);
    NDArray scalar = inputs.get(Tensor.TRANSITION_SCALAR);
    NDArray exact = inputs.get(Tensor.DISCARD_EXACT);
    NDArray codes = inputs.get(Tensor.TRANSITION_CODE);
    NDArray rows = inputs.index().transitionRows();
    return context.scoped(
        scope -> {
          NDArray packed =
              pack.pack(
                  category,
                  inputs.index().columns(pack),
                  scope.value(table),
                  scope.toCompute(scalar),
                  scope.toCompute(exact));
          NDArray start =
              scope
                  .linear(packed, project, projectBias)
                  .add(scope.linear(tileStates(scope, inputs, states), tileEntry, null));
          NDArray ids = codes.toType(DataType.INT32, false);
          var offsets = new CandidateSegments.Offsets(attention.codes(scope), ids);
          if (segments != null) offsets = segments.add(scope, offsets);
          NDArray attended =
              TransitionAttention.attend(
                  scope,
                  attention.queries(scope, start),
                  attention.memory(scope, states, null),
                  rows,
                  offsets.table(),
                  offsets.ids());
          NDArray residual = attention.residual(scope, start, attended);
          return ffn.add(scope, added == null ? residual : residual.add(added));
        },
        states,
        added,
        category,
        scalar,
        exact,
        codes,
        rows);
  }

  /** 捨てる牌の状態 [遷移, H]。牌が無ければ 0。 */
  private NDArray tileStates(Context context, NetworkInputs inputs, NDArray states) {
    NDArray tile = inputs.discarded();
    NDArray position =
        inputs.index().transitionRows().mul(fixedTokens).add(firstTile - 1).add(tile.maximum(1));
    NDArray present = tile.gt(0).toType(context.compute(), false).expandDims(1);
    NDArray flat = states.reshape(-1, states.getShape().getLastDimension());
    return NDArrays.gatherRows(flat, position).mul(present);
  }

  void writeEmbedding(WeightWriter out, InputFormat format) {
    EmbeddingTables.ofTransitions(format).write(out, table, project, projectBias, null);
  }

  void write(WeightWriter out) {
    attention.writeMemory(out);
    out.matrix(tileEntry);
    attention.writeQuery(out);
    ffn.write(out);
    attention.writeCodes(out);
  }
}
