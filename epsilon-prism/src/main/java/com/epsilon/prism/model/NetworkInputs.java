package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.types.DataType;
import com.epsilon.prism.input.HostBatch;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.InputSchema.RelationAttribute;
import com.epsilon.prism.input.InputSchema.TransitionField;

/** 1 回の順伝播の入力。領域ごとの配列と、行・トークン・手の対応を引く添字を持つ。1 つのスレッドが使う。 */
public final class NetworkInputs {

  private final InputTensors tensors;
  private final BatchIndex index;

  /** 1 度作った、トークンの組の関係のコード。並べたネットワークが同じ物を読む。 */
  private NDArray relations;

  private NetworkInputs(InputTensors tensors, BatchIndex index) {
    this.tensors = tensors;
    this.index = index;
  }

  /**
   * バッチの領域を送り、添字を staging に載せる。添字は、順伝播の前に staging から送る。
   *
   * @param manager 配列を作るマネージャー。順伝播が作る配列も、ここに付く
   */
  public static NetworkInputs stage(NDManager manager, HostBatch batch, Staging staging) {
    return new NetworkInputs(
        InputTensors.send(manager, batch), new BatchIndex(HostColumns.of(batch), staging));
  }

  /** 手を絞って送った入力と、その行と手の表から、順伝播の添字を staging に載せる。 */
  public static NetworkInputs stage(InputTensors tensors, HostColumns columns, Staging staging) {
    return new NetworkInputs(tensors, new BatchIndex(columns, staging));
  }

  public InputTensors tensors() {
    return tensors;
  }

  BatchIndex index() {
    return index;
  }

  NDArray get(Tensor tensor) {
    return tensors.get(tensor);
  }

  InputFormat format() {
    return tensors.format();
  }

  NDManager manager() {
    return get(Tensor.ROW_COLUMN).getManager();
  }

  /** 遷移ごとの、捨てる牌のトークンの番号 + 1 [遷移]（INT32）。鳴いた後に打牌があればその牌、無ければ主牌。どちらも無ければ 0。 */
  NDArray discarded() {
    var layout = format().transition();
    NDArray called = transitionField(layout.column(TransitionField.CALL_DISCARD));
    NDArray main = transitionField(layout.column(TransitionField.MAIN_TILE));
    return NDArrays.where(called.gt(0), called, main);
  }

  private NDArray transitionField(int column) {
    return get(Tensor.TRANSITION_CATEGORY)
        .get(new NDIndex(":, {}", column))
        .toType(DataType.INT32, false);
  }

  /** トークンの位置ごとの、関係の属性 [行, S]（INT32）。トークンの無い位置は 0。 */
  NDArray relation(RelationAttribute attribute, int repeat) {
    int column = format().relation().column(attribute, repeat);
    return index.place(
        get(Tensor.RELATION).get(new NDIndex(":, {}", column)).toType(DataType.INT32, false));
  }

  /**
   * 先頭の queries 個のトークンと全てのトークンの組の、関係のコード [行, queries, S, 2]（{@link RelationCodes}）。前に作った物の先頭で足りれば、
   * それを使う。
   */
  NDArray relationCodes(int queries) {
    if (relations == null || relations.getShape().get(1) < queries) {
      relations = RelationCodes.of(this, queries);
    }
    return Context.span(relations, 0, queries);
  }
}
