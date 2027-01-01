package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import com.epsilon.agent.facts.MahjongTileRelation;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.InputSchema.RelationAttribute;

/**
 * 遷移の表現から、局・席・牌とイベントを読む段。{@link TransitionAttention} だけを持つ。
 *
 * <p>局・席・牌のコードは、候補の層と同じ遷移のコード。イベントのコードは、捨てる牌とイベントの牌の関係で、遷移のコードの後ろに、どちらかの牌が無い時の
 * 1 つと、関係の種類（{@link MahjongTileRelation}）ごとの 1 つが並ぶ。
 *
 * <p>行ごとに違うイベントの数は、ヘッドごとのキーに次元を 1 つ足してそろえる。クエリのその次元は 1 で、イベントの無い位置のキーだけが
 * {@link #ABSENT} を持ち、Attention から外れる。
 */
final class EventReread extends Module {

  /** イベントの無い位置のキーの、足した次元の値。 */
  private static final float ABSENT = -1e9f;

  /** 次元を 1 つ足した、ヘッドごとのキーの幅。 */
  private static final int KEY_WIDTH = PrismShape.HEAD_WIDTH + 1;

  private final int fixedTokens;
  private final int width;
  private final int heads;

  /** 捨てる牌とイベントの牌の、どちらかが無い時のコード。 */
  private final int unrelated;

  /** イベントの無い位置のコード。学ぶ表の次の行を指す。 */
  private final int absent;

  private final TransitionAttention attention;

  EventReread(PrismShape shape, InputFormat format) {
    fixedTokens = format.fixedTokens();
    width = shape.attention();
    heads = shape.heads();
    unrelated = format.keys().codes();
    absent = unrelated + 1 + MahjongTileRelation.values().length;
    attention = new TransitionAttention(this, shape, absent, true);
  }

  /**
   * 遷移の表現を更新する。
   *
   * @param transitions 遷移の表現 [遷移, H]（計算の型）
   * @param states 幹の出力の局・席・牌 [行, 局・席・牌, H]（計算の型）
   * @param events 幹の出力のイベント [行, 最大のイベント数, H]（計算の型）。1 つも無ければ null
   * @return [遷移, H]（計算の型）
   */
  NDArray forward(
      Context context, NetworkInputs inputs, NDArray transitions, NDArray states, NDArray events) {
    return context.scoped(
        scope -> {
          NDArray queries = attention.queries(scope, transitions);
          NDArray ones = scope.working().ones(new Shape(queries.getShape().get(0), heads, 1));
          NDArray attended =
              TransitionAttention.attend(
                  scope,
                  queries.concat(ones, 2),
                  widen(scope, attention.memory(scope, states, events), 0),
                  inputs.index().transitionRows(),
                  table(scope),
                  codes(inputs));
          return attention.residual(scope, transitions, attended);
        },
        transitions,
        states,
        events,
        inputs.get(Tensor.TRANSITION_CODE),
        inputs.get(Tensor.TRANSITION_CATEGORY),
        inputs.get(Tensor.RELATION),
        inputs.index().tokenMask(),
        inputs.index().tileRelations());
  }

  /** コードごとの差分の表。最後に、イベントの無い位置の行を足す。 */
  private NDArray table(Context context) {
    NDManager working = context.working();
    NDArray none = working.zeros(new Shape(1, 2L * width), DataType.FLOAT32);
    return widen(context, attention.codes(context), 0).concat(widen(context, none, ABSENT), 0);
  }

  /** キーとバリュー [..., 2A] の、ヘッドごとのキーの後ろに、同じ値の次元を 1 つ足す。 */
  private NDArray widen(Context context, NDArray keyValues, float value) {
    NDArray flat = keyValues.reshape(-1, 2L * width);
    long rows = flat.getShape().get(0);
    NDArray keys = Context.span(flat, 0, width).reshape(rows, heads, PrismShape.HEAD_WIDTH);
    NDArray added = context.working().full(new Shape(rows, heads, 1), value, DataType.FLOAT32);
    long[] shape = keyValues.getShape().getShape().clone();
    shape[shape.length - 1] = (long) heads * KEY_WIDTH + width;
    return keys.concat(added, 2)
        .reshape(rows, (long) heads * KEY_WIDTH)
        .concat(Context.span(flat, width, 2L * width), 1)
        .reshape(new Shape(shape));
  }

  /** 遷移とトークンの組のコード [遷移, 局・席・牌 + 最大のイベント数]（INT32）。 */
  private NDArray codes(NetworkInputs inputs) {
    BatchIndex index = inputs.index();
    NDArray fixed =
        Context.span(inputs.get(Tensor.TRANSITION_CODE), 0, fixedTokens)
            .toType(DataType.INT32, false);
    if (index.maxEvents() == 0) return fixed;
    NDArray tiles = events(index, inputs.relation(RelationAttribute.TILE, 0));
    NDArray present = events(index, index.tokenMask()).gt(0);
    NDArray events = index.related(inputs.discarded().expandDims(1), tiles).add(unrelated);
    return fixed.concat(NDArrays.where(present, events, events.onesLike().mul(absent)), 1);
  }

  /** トークンの値 [行, S] の、遷移の行のイベントの分 [遷移, 最大のイベント数]。 */
  private NDArray events(BatchIndex index, NDArray values) {
    return NDArrays.gatherRows(
        Context.span(values, fixedTokens, index.tokens()), index.transitionRows());
  }

  void write(WeightWriter out) {
    attention.write(out);
  }
}
