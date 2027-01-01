package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import com.epsilon.prism.input.InputBlob.ActionColumn;
import com.epsilon.prism.input.InputBlob.Composition;
import com.epsilon.prism.input.InputBlob.RowColumn;
import com.epsilon.prism.input.InputSchema.ActionRole;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.ToLongFunction;
import java.util.stream.IntStream;

/**
 * 打牌の値 B とゲートの差 Δ から、手の価値 s を組み立てる添字。
 *
 * <pre>
 * 打牌       s = B(t)
 * 立直       s = B(同じ牌を切るダマの遷移) + Δ
 * 応答       s = Δ                                      PASS は 0
 * 手番の終わり s = max_{打牌・立直} s + Δ                    暗槓・加槓・九種九牌・ツモ和了
 * </pre>
 */
final class ComposedIndex {

  /** 最大を取る候補でない手に置く値。 */
  private static final float FLOOR = -1e30f;

  /** Δ を出す手の数。 */
  final int gates;

  /** 手ごとの、読む B の遷移と、読む Δ のゲート。読まない手は、最後に足した 0 を指す。 */
  private final Staging.Section values;

  private final Staging.Section deltas;

  /** 手の、[行 × 手の容量] の中の位置と、手の行。 */
  private final Staging.Section slots;

  private final Staging.Section rows;

  /** 最大を取る候補（打牌と立直）の印 [行, 手の容量]（BOOLEAN）。 */
  private final Staging.Section candidates;

  /** 最大に Δ を足す手で 1 の印 [手]（FP32）。その手が無ければ null。 */
  private final Staging.Section turns;

  private final Shape dense;

  /** ゲートの手・種類・行 [ゲート]（INT64）。ゲートが無ければ null。 */
  private final Staging.Section gateActions;

  private final Staging.Section gateKinds;
  private final Staging.Section gateRows;

  /** ゲートの手と、比べる手の遷移の組。ゲートが無ければ null。 */
  final SoftmaxGroups chosen;

  final SoftmaxGroups base;

  ComposedIndex(HostColumns batch, Staging staging) {
    int actions = batch.actions();
    int capacity = 0;
    for (int row = 0; row < batch.rows(); row++) {
      capacity = Math.max(capacity, batch.row(row, RowColumn.ACTIONS));
    }
    dense = new Shape(batch.rows(), capacity);

    var gated = new ArrayList<Integer>();
    long[] value = new long[actions];
    long[] delta = new long[actions];
    long[] slot = new long[actions];
    long[] row = new long[actions];
    float[] turn = new float[actions];
    boolean[] candidate = new boolean[batch.rows() * capacity];
    boolean anyTurn = false;
    Arrays.fill(value, batch.transitions());
    for (int action = 0; action < actions; action++) {
      int owner = batch.action(action, ActionColumn.ROW);
      ActionRole role = batch.role(action);
      row[action] = owner;
      slot[action] = (long) owner * capacity + action - batch.row(owner, RowColumn.FIRST_ACTION);
      switch (role.composition()) {
        case DISCARD_VALUE -> value[action] = batch.firstTransition(action);
        case RIICHI_GATE -> value[action] = batch.firstTransition(baseAction(batch, action));
        case TURN_GATE -> {
          turn[action] = 1;
          anyTurn = true;
        }
        case RESPONSE_GATE, ZERO -> {}
      }
      candidate[(int) slot[action]] = value[action] != batch.transitions();
      delta[action] = role.gate() ? gated.size() : -1;
      if (role.gate()) gated.add(action);
    }
    gates = gated.size();
    for (int action = 0; action < actions; action++) if (delta[action] < 0) delta[action] = gates;
    values = staging.add(value, new Shape(actions));
    deltas = staging.add(delta, new Shape(actions));
    rows = staging.add(row, new Shape(actions));
    slots = staging.add(slot, new Shape(actions));
    candidates = staging.add(candidate, dense);
    turns = anyTurn ? staging.add(turn, new Shape(actions)) : null;

    if (gates == 0) {
      gateActions = gateKinds = gateRows = null;
      chosen = base = null;
      return;
    }
    gateActions = gateColumn(gated, staging, action -> action);
    gateKinds = gateColumn(gated, staging, a -> GateValue.kind(batch.format(), batch.role(a)));
    gateRows = gateColumn(gated, staging, a -> batch.action(a, ActionColumn.ROW));
    chosen = chosen(batch, gated, staging);
    base = compared(batch, gated, staging);
  }

  private static Staging.Section gateColumn(
      List<Integer> gated, Staging staging, ToLongFunction<Integer> value) {
    return staging.add(gated.stream().mapToLong(value).toArray(), new Shape(gated.size()));
  }

  private static SoftmaxGroups chosen(HostColumns batch, List<Integer> gated, Staging staging) {
    var groups = new SoftmaxGroups.Builder(gated.size());
    for (int action : gated) groups.add(batch.firstTransition(action), batch.transitions(action));
    return groups.build(1, staging);
  }

  /** 比べる手の組。手番の終わりのゲートは、行の全ての代表の打牌と比べる。 */
  private static SoftmaxGroups compared(HostColumns batch, List<Integer> gated, Staging staging) {
    int[][] discards = new int[batch.rows()][];
    int widest = 0;
    for (int row = 0; row < batch.rows(); row++) {
      discards[row] = discards(batch, row);
      widest = Math.max(widest, discards[row].length);
    }
    var groups = new SoftmaxGroups.Builder(gated.size());
    for (int action : gated) {
      if (batch.role(action).composition() == Composition.TURN_GATE) {
        int[] all = discards[batch.action(action, ActionColumn.ROW)];
        groups.add(all, 0, all.length);
      } else {
        groups.add(batch.firstTransition(baseAction(batch, action)), 1);
      }
    }
    // 和を取る順は表の幅で決まる。幅をバッチの行だけで決め、同じ行の結果が、ゲートのある行の並びで変わらないようにする。
    return groups.build(widest, staging);
  }

  /** 行の代表の打牌の遷移。 */
  private static int[] discards(HostColumns batch, int row) {
    int first = batch.row(row, RowColumn.FIRST_ACTION);
    return IntStream.range(first, first + batch.row(row, RowColumn.ACTIONS))
        .filter(a -> batch.role(a) == ActionRole.DISCARD && batch.representative(a) == a)
        .map(batch::firstTransition)
        .toArray();
  }

  /** 立直ならダマで同じ牌を切る手、応答なら PASS。 */
  private static int baseAction(HostColumns batch, int action) {
    int base = batch.action(action, ActionColumn.BASE);
    if (base < 0) throw new IllegalArgumentException("action " + action + " needs a base action");
    return base;
  }

  NDArray gateActions() {
    return gateActions.array();
  }

  NDArray gateKinds() {
    return gateKinds.array();
  }

  NDArray gateRows() {
    return gateRows.array();
  }

  /**
   * 手の価値を組み立てる。
   *
   * @param discards B [遷移]（FP32）
   * @param gated Δ [ゲート]（FP32）。ゲートが無ければ null
   * @return s [手]（FP32）
   */
  NDArray compose(NDArray discards, NDArray gated) {
    NDArray zero = discards.getManager().zeros(new Shape(1), DataType.FLOAT32);
    NDArray scores = NDArrays.gatherRows(discards.concat(zero, 0), values.array());
    if (gates > 0) {
      scores = scores.add(NDArrays.gatherRows(gated.concat(zero, 0), deltas.array()));
    }
    if (turns == null) return scores;
    NDArray table = NDArrays.scatterRows(scores, slots.array(), dense.size()).reshape(dense);
    NDArray floor = table.getManager().full(dense, FLOOR);
    NDArray best = NDArrays.where(candidates.array(), table, floor).max(new int[] {1});
    return scores.add(NDArrays.gatherRows(best, rows.array()).mul(turns.array()));
  }
}
