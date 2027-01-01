package com.epsilon.prism.model;

import com.epsilon.prism.Limits;
import com.epsilon.prism.input.HostBatch;
import com.epsilon.prism.input.InputBlob.ActionColumn;
import com.epsilon.prism.input.InputBlob.Axis;
import com.epsilon.prism.input.InputBlob.RowColumn;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.InputSchema.ActionRole;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * 1 つのバッチの件数と、行と手の番号の表。順伝播の添字をホストで作るときに読む。
 *
 * <p>行のイベント・手・遷移は、行の順にすき間なく並ぶ。手は、自分の行の続いた遷移を 1 つ以上持つか、遷移を持つ同じ行の手（代表）を指す。
 *
 * @param rowColumns 行の表 [行, {@link RowColumn}]
 * @param actionColumns 手の表 [手, {@link ActionColumn}]
 */
public record HostColumns(
    InputFormat format,
    int rows,
    int events,
    int transitions,
    int actions,
    int[] rowColumns,
    int[] actionColumns) {

  private static final int ROW_WIDTH = RowColumn.values().length;
  private static final int ACTION_WIDTH = ActionColumn.values().length;

  /** 計画を確定したバッチから読む。 */
  static HostColumns of(HostBatch batch) {
    var plan = batch.plan();
    int rows = plan.rows();
    int actions = plan.count(Axis.ACTION);
    return new HostColumns(
        plan.format(),
        rows,
        plan.count(Axis.EVENT),
        plan.count(Axis.TRANSITION),
        actions,
        ints(batch, Tensor.ROW_COLUMN, rows * ROW_WIDTH),
        ints(batch, Tensor.ACTION_COLUMN, actions * ACTION_WIDTH));
  }

  private static int[] ints(HostBatch batch, Tensor tensor, int count) {
    int[] values = new int[count];
    ByteBuffer section = batch.blob().slice(batch.plan().offset(tensor), count * Integer.BYTES);
    section.order(ByteOrder.LITTLE_ENDIAN).asIntBuffer().get(values);
    return values;
  }

  public int row(int row, RowColumn column) {
    return rowColumns[row * ROW_WIDTH + column.ordinal()];
  }

  public int action(int action, ActionColumn column) {
    return actionColumns[action * ACTION_WIDTH + column.ordinal()];
  }

  ActionRole role(int action) {
    return format.roles().get(action(action, ActionColumn.ROLE));
  }

  /** 手の遷移を持つ手。自分が持つなら自分。 */
  int representative(int action) {
    return action(action, ActionColumn.REPRESENTATIVE);
  }

  /** 手の最初の遷移。 */
  int firstTransition(int action) {
    return action(representative(action), ActionColumn.FIRST_TRANSITION);
  }

  /** 手の遷移の数。 */
  int transitions(int action) {
    return action(representative(action), ActionColumn.TRANSITIONS);
  }

  /**
   * 並びを確かめる。
   *
   * @throws IllegalArgumentException 行の範囲にすき間があるとき、または手の指す先が自分の行の外にあるとき
   */
  void validate() {
    contiguous(RowColumn.FIRST_EVENT, RowColumn.EVENTS, events, 0, format.maxEvents());
    contiguous(RowColumn.FIRST_ACTION, RowColumn.ACTIONS, actions, 1, Limits.MAX_LEGAL_ACTIONS);
    contiguous(
        RowColumn.FIRST_TRANSITION, RowColumn.TRANSITIONS, transitions, 1, Limits.MAX_TRANSITIONS);
    for (int row = 0; row < rows; row++) {
      int first = row(row, RowColumn.FIRST_ACTION);
      int end = first + row(row, RowColumn.ACTIONS);
      for (int action = first; action < end; action++) validate(action, row, first, end);
    }
  }

  private void contiguous(RowColumn first, RowColumn count, int total, int minimum, int maximum) {
    int next = 0;
    for (int row = 0; row < rows; row++) {
      int length = row(row, count);
      if (row(row, first) != next || length < minimum || length > maximum) {
        throw new IllegalArgumentException("invalid " + count + " of row " + row);
      }
      next += length;
    }
    if (next != total) {
      throw new IllegalArgumentException(count + " sum to " + next + ", expected " + total);
    }
  }

  /** 行の手 [first, end) の 1 つを確かめる。 */
  private void validate(int action, int row, int first, int end) {
    int base = action(action, ActionColumn.BASE);
    int owner = representative(action);
    boolean inRow =
        action(action, ActionColumn.ROW) == row
            && (base == -1 || base >= first && base < end)
            && owner >= first
            && owner < end;
    if (!inRow || representative(owner) != owner || role(owner) != role(action)) {
      throw new IllegalArgumentException("action " + action + " points outside its row or role");
    }
    int count = action(action, ActionColumn.TRANSITIONS);
    if (owner != action) {
      if (count != 0)
        throw new IllegalArgumentException("action " + action + " owns no transition");
      return;
    }
    int from = action(action, ActionColumn.FIRST_TRANSITION);
    int limit = row(row, RowColumn.FIRST_TRANSITION) + row(row, RowColumn.TRANSITIONS);
    if (count < 1 || from < row(row, RowColumn.FIRST_TRANSITION) || from + count > limit) {
      throw new IllegalArgumentException("action " + action + " has transitions outside its row");
    }
  }
}
