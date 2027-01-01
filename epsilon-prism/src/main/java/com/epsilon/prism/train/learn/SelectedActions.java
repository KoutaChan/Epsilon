package com.epsilon.prism.train.learn;

import ai.djl.ndarray.NDManager;
import com.epsilon.prism.input.BatchPlan;
import com.epsilon.prism.input.HostBatch;
import com.epsilon.prism.input.InputBlob.ActionColumn;
import com.epsilon.prism.input.InputBlob.Axis;
import com.epsilon.prism.input.InputBlob.Composition;
import com.epsilon.prism.input.InputBlob.RowColumn;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.model.HostColumns;
import com.epsilon.prism.model.InputTensors;
import com.epsilon.prism.train.compare.Comparison;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.IntBuffer;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;

/** 1 束の観測と、比べた手とその基準だけに絞った入力。転送が終わるまで使い回さない。 */
final class SelectedActions {
  private final InputFormat format;
  private final HostBatch host;
  private final Map<Tensor, ByteBuffer> sections = new EnumMap<>(Tensor.class);
  private final List<Comparison> rows = new ArrayList<>();
  private ByteBuffer packed = ByteBuffer.allocateDirect(0);
  private int transitions;
  private int actions;

  SelectedActions(HostBatch host) {
    this.host = host;
    format = host.plan().format();
  }

  HostBatch host() {
    return host;
  }

  List<Comparison> rows() {
    return rows;
  }

  HostColumns columns() {
    var plan = host.plan();
    return new HostColumns(
        format,
        plan.rows(),
        plan.count(Axis.EVENT),
        transitions,
        actions,
        ints(Tensor.ROW_COLUMN),
        ints(Tensor.ACTION_COLUMN));
  }

  InputTensors send(NDManager manager) {
    var plan = host.plan();
    return InputTensors.send(
        manager, format, plan.rows(), plan.count(Axis.EVENT), transitions, actions, sections);
  }

  EventGroups groups() {
    return new EventGroups(
        section(Tensor.EVENT_CATEGORY),
        section(Tensor.EVENT_SCALAR),
        host.plan().count(Axis.EVENT));
  }

  private int[] ints(Tensor tensor) {
    var values = new int[count(tensor) * format.width(tensor)];
    sections.get(tensor).asIntBuffer().get(values);
    return values;
  }

  private ByteBuffer section(Tensor tensor) {
    var plan = host.plan();
    int bytes = plan.count(tensor.axis()) * width(tensor);
    return host.blob().slice(plan.offset(tensor), bytes).order(ByteOrder.nativeOrder());
  }

  /**
   * 目的関数が読む手と、その値の基準になる手だけを残して詰める。候補どうしは互いを読まないので、残した手の表現と価値は変わらない。
   * 局面の側は全ての合法手から作った事実を持つので、そのまま送る。
   */
  void select(List<Comparison> source) {
    var plan = host.plan();
    var columns = section(Tensor.ACTION_COLUMN).asIntBuffer();
    int total = plan.count(Axis.ACTION);
    var keep = new boolean[total];
    var place = new int[total];
    locate(source, columns, keep, place);
    allocateSections();
    copyRows(columns, keep, place);
  }

  /** 残す手を決め、手と遷移の数を数えながら、詰め直した後の手の番号を付ける。 */
  private void locate(List<Comparison> source, IntBuffer columns, boolean[] keep, int[] place) {
    var plan = host.plan();
    int columnWidth = ActionColumn.values().length;
    rows.clear();
    actions = 0;
    transitions = 0;
    for (int r = 0; r < source.size(); r++) {
      var x = source.get(r);
      int first = plan.firstAction(r);
      int end = first + plan.actions(r);
      boolean needsTurnBase = false;
      for (int a = 0; a < x.legal(); a++) {
        if (!x.compares(a)) continue;
        keep[first + a] = true;
        int base = columns.get((first + a) * columnWidth + ActionColumn.BASE.ordinal());
        if (base >= 0) keep[base] = true;
        int role = columns.get((first + a) * columnWidth + ActionColumn.ROLE.ordinal());
        needsTurnBase |= format.roles().get(role).composition() == Composition.TURN_GATE;
      }
      int start = actions;
      for (int a = first; a < end; a++) {
        // 手番のゲートの基準は、通常打牌と立直打牌のうち第 1 軸の値が最大の手。計算するまで決まらないので、全部を残す。
        if (needsTurnBase) {
          int role = columns.get(a * columnWidth + ActionColumn.ROLE.ordinal());
          var composition = format.roles().get(role).composition();
          if (composition == Composition.DISCARD_VALUE || composition == Composition.RIICHI_GATE)
            keep[a] = true;
        }
        if (!keep[a]) continue;
        place[a] = actions++;
        transitions += columns.get(a * columnWidth + ActionColumn.TRANSITIONS.ordinal());
      }
      rows.add(x.select(actions - start, a -> place[first + a] - start));
    }
  }

  /** 詰め直す領域の置き場を決める。局面の側は元のバッファを指したままにする。 */
  private void allocateSections() {
    int bytes = 0;
    for (var tensor : Tensor.values())
      if (moves(tensor)) bytes += align(count(tensor) * width(tensor));
    if (packed.capacity() < bytes) {
      // 詰め直す領域は、どれも元のバッファの同じ領域より大きくならない。
      int most = host.blob().capacity();
      packed = ByteBuffer.allocateDirect((int) Math.min(bytes + bytes / 2L, most));
    }
    int at = 0;
    sections.clear();
    for (var tensor : Tensor.values()) {
      if (!moves(tensor)) {
        sections.put(tensor, section(tensor));
        continue;
      }
      int size = count(tensor) * width(tensor);
      sections.put(tensor, packed.slice(at, size).order(ByteOrder.nativeOrder()));
      at += align(size);
    }
  }

  /** 行と手の索引を書き直し、残す手とその遷移の値を順に写す。 */
  private void copyRows(IntBuffer columns, boolean[] keep, int[] place) {
    var plan = host.plan();
    var heads = section(Tensor.ROW_COLUMN).asIntBuffer();
    int columnWidth = ActionColumn.values().length;
    var newColumns = sections.get(Tensor.ACTION_COLUMN).asIntBuffer();
    var newHeads = sections.get(Tensor.ROW_COLUMN).asIntBuffer();
    int action = 0;
    int transition = 0;
    int headWidth = RowColumn.values().length;
    for (int r = 0; r < plan.rows(); r++) {
      int first = plan.firstAction(r);
      int end = first + plan.actions(r);
      for (int c = 0; c < headWidth; c++)
        newHeads.put(r * headWidth + c, heads.get(r * headWidth + c));
      newHeads.put(r * headWidth + RowColumn.FIRST_ACTION.ordinal(), action);
      newHeads.put(r * headWidth + RowColumn.FIRST_TRANSITION.ordinal(), transition);
      for (int a = first; a < end; a++) {
        if (!keep[a]) continue;
        int from = columns.get(a * columnWidth + ActionColumn.FIRST_TRANSITION.ordinal());
        int count = columns.get(a * columnWidth + ActionColumn.TRANSITIONS.ordinal());
        int base = columns.get(a * columnWidth + ActionColumn.BASE.ordinal());
        int to = action * columnWidth;
        newColumns.put(to + ActionColumn.ROW.ordinal(), r);
        newColumns.put(to + ActionColumn.FIRST_TRANSITION.ordinal(), transition);
        newColumns.put(to + ActionColumn.TRANSITIONS.ordinal(), count);
        newColumns.put(
            to + ActionColumn.ROLE.ordinal(),
            columns.get(a * columnWidth + ActionColumn.ROLE.ordinal()));
        newColumns.put(to + ActionColumn.BASE.ordinal(), base < 0 ? base : place[base]);
        newColumns.put(to + ActionColumn.REPRESENTATIVE.ordinal(), action);
        for (var tensor : Tensor.values()) {
          if (tensor.axis() == Axis.TRANSITION) copy(tensor, from, transition, count);
          else if (tensor == Tensor.ACTION_EXACT) copy(tensor, a, action, 1);
        }
        action++;
        transition += count;
      }
      newHeads.put(
          r * headWidth + RowColumn.ACTIONS.ordinal(),
          action - newHeads.get(r * headWidth + RowColumn.FIRST_ACTION.ordinal()));
      newHeads.put(
          r * headWidth + RowColumn.TRANSITIONS.ordinal(),
          transition - newHeads.get(r * headWidth + RowColumn.FIRST_TRANSITION.ordinal()));
    }
    assert action == actions && transition == transitions;
  }

  private void copy(Tensor tensor, int from, int to, int count) {
    int width = width(tensor);
    sections
        .get(tensor)
        .put(to * width, host.blob(), host.plan().offset(tensor) + from * width, count * width);
  }

  private int count(Tensor tensor) {
    return switch (tensor.axis()) {
      case TRANSITION -> transitions;
      case ACTION -> actions;
      default -> host.plan().count(tensor.axis());
    };
  }

  private static boolean moves(Tensor tensor) {
    return tensor.axis() == Axis.TRANSITION
        || tensor.axis() == Axis.ACTION
        || tensor == Tensor.ROW_COLUMN;
  }

  private int width(Tensor tensor) {
    return format.width(tensor) * tensor.element().bytes();
  }

  private static int align(int bytes) {
    return Math.ceilDiv(bytes, BatchPlan.TENSOR_ALIGNMENT) * BatchPlan.TENSOR_ALIGNMENT;
  }
}
