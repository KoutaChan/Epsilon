package com.epsilon.prism.input;

import com.epsilon.agent.observe.Observation;
import com.epsilon.prism.Limits;
import com.epsilon.prism.input.InputBlob.Axis;
import com.epsilon.prism.input.InputBlob.Tensor;
import java.util.Objects;

/**
 * 1 つのバッチの、行の位置と、入力のバッファの中の領域の位置。
 *
 * <p>行の位置は、判断のイベント・遷移・手の数の累積和で決まる。領域は {@link Tensor} の順に、先頭を {@link #TENSOR_ALIGNMENT}
 * バイトにそろえて詰めるので、使うのはバッファの先頭から {@link #bytes} バイトだけになる。
 *
 * <p>トークンの軸（{@link Axis#TOKEN}）には、局・席・牌・イベントのトークンが、型ごとに全ての行の分を続けて並ぶ。
 *
 * <p>{@link #clear} の後に行ごとに {@link #add} を呼び、{@link #seal} で確定する。確定した後は、何本かのスレッドが同時に読んでよい。
 */
public final class BatchPlan {

  /** 領域の先頭をそろえるバイト数。 */
  public static final int TENSOR_ALIGNMENT = 256;

  private static final Tensor[] TENSORS = Tensor.values();
  private static final Axis[] AXES = Axis.values();
  private static final int OPEN = -1;

  private final InputFormat format;
  private final Capacity capacity;
  private final int[] elementBytes;
  private final int[] firstEvent;
  private final int[] firstTransition;
  private final int[] firstAction;
  private final int[] offsets = new int[TENSORS.length];
  private int rows;
  private int bytes = OPEN;

  /**
   * 1 つのバッチの上限。
   *
   * @param rows 行の数
   * @param events 全ての行のイベントの数
   * @param transitions 全ての行の遷移の数
   * @param actions 全ての行の手の数
   */
  public record Capacity(int rows, int events, int transitions, int actions) {

    private static final int MAX_ROWS = 4096;
    private static final int MAX_TOKENS = 393_216;

    /** 1 つのバッチに詰める、最も大きな上限。 */
    public static Capacity standard(InputFormat format) {
      return new Capacity(MAX_ROWS, MAX_TOKENS - format.fixedTokens() * MAX_ROWS, 98_304, 131_072);
    }

    /** どんな判断でも rows 行が入る上限。どの軸も {@link #standard} は超えないので、行が多いと入りきらないことがある。 */
    public static Capacity of(InputFormat format, int rows) {
      Capacity most = standard(format);
      return new Capacity(
          Math.min(rows, most.rows),
          (int) Math.min((long) rows * format.maxEvents(), most.events),
          (int) Math.min((long) rows * Limits.MAX_TRANSITIONS, most.transitions),
          (int) Math.min((long) rows * Limits.MAX_LEGAL_ACTIONS, most.actions));
    }
  }

  /**
   * @throws IllegalArgumentException 上限が小さく、1 行が入りきらないことがあるとき
   */
  public BatchPlan(InputFormat format, Capacity capacity) {
    if (capacity.rows < 1
        || capacity.events < format.maxEvents()
        || capacity.transitions < Limits.MAX_TRANSITIONS
        || capacity.actions < Limits.MAX_LEGAL_ACTIONS) {
      throw new IllegalArgumentException("One row of " + format + " does not fit " + capacity);
    }
    this.format = format;
    this.capacity = capacity;
    elementBytes = elementBytes(format);
    firstEvent = new int[capacity.rows + 1];
    firstTransition = new int[capacity.rows + 1];
    firstAction = new int[capacity.rows + 1];
  }

  /** 上限まで詰めたときの、バッファのバイト数。 */
  public static int maxBytes(InputFormat format, Capacity capacity) {
    return layout(
        format,
        elementBytes(format),
        capacity.rows,
        capacity.events,
        capacity.transitions,
        capacity.actions,
        null);
  }

  public InputFormat format() {
    return format;
  }

  public Capacity capacity() {
    return capacity;
  }

  /** 全ての行を捨てて、行を足せる状態に戻す。 */
  public void clear() {
    rows = 0;
    bytes = OPEN;
  }

  /**
   * 行を足す。
   *
   * @param o 行の判断。イベント・遷移・手の数だけを読む
   * @return 行の番号。入りきらなければ、行を足さずに -1
   */
  public int add(Observation o) {
    requireOpen();
    int transitions = o.transitions();
    if (format.separateDiscards()) transitions += twins(o);
    int events = firstEvent[rows] + o.publicEvents();
    int lastTransition = firstTransition[rows] + transitions;
    int actions = firstAction[rows] + o.legalActions();
    if (rows == capacity.rows
        || events > capacity.events
        || lastTransition > capacity.transitions
        || actions > capacity.actions) {
      return -1;
    }
    firstEvent[rows + 1] = events;
    firstTransition[rows + 1] = lastTransition;
    firstAction[rows + 1] = actions;
    return rows++;
  }

  /** 同じ牌の手出しとツモ切りの組のうち、判断の遷移を持たない方の打牌の数。 */
  private static int twins(Observation o) {
    int twins = 0;
    for (int action = 0; action < o.legalActions(); action++) {
      if (o.representative(action) != action) twins++;
    }
    if (o.transitions() + twins > Limits.MAX_TRANSITIONS) {
      throw new IllegalStateException("Too many transitions: " + (o.transitions() + twins));
    }
    return twins;
  }

  /** 行を足し終えて、領域の位置を決める。 */
  public void seal() {
    requireOpen();
    if (rows == 0) throw new IllegalStateException("The batch has no rows");
    bytes =
        layout(
            format,
            elementBytes,
            rows,
            firstEvent[rows],
            firstTransition[rows],
            firstAction[rows],
            offsets);
  }

  /** 使うバッファのバイト数。 */
  public int bytes() {
    requireSealed();
    return bytes;
  }

  /** 領域の先頭の、バッファの中の位置（バイト）。 */
  public int offset(Tensor tensor) {
    requireSealed();
    return offsets[tensor.ordinal()];
  }

  public int rows() {
    return rows;
  }

  /** 軸の要素の数。 */
  public int count(Axis axis) {
    return count(format, axis, rows, firstEvent[rows], firstTransition[rows], firstAction[rows]);
  }

  /**
   * トークンの軸の中で、1 つの型のトークンが始まる位置。
   *
   * @param axis トークンの型の軸（{@link Axis#ROW} は局のトークン）
   */
  int tokenStart(Axis axis) {
    if (axis.ordinal() >= Axis.TOKEN.ordinal()) {
      throw new IllegalArgumentException("Not a token type: " + axis);
    }
    int start = 0;
    for (int before = 0; before < axis.ordinal(); before++) start += count(AXES[before]);
    return start;
  }

  /** 行の最初のイベント。 */
  public int firstEvent(int row) {
    return firstEvent[Objects.checkIndex(row, rows)];
  }

  /** 行のイベントの数。 */
  public int events(int row) {
    return firstEvent[Objects.checkIndex(row, rows) + 1] - firstEvent[row];
  }

  /** 行の最初の遷移。 */
  public int firstTransition(int row) {
    return firstTransition[Objects.checkIndex(row, rows)];
  }

  /** 行の遷移の数。 */
  public int transitions(int row) {
    return firstTransition[Objects.checkIndex(row, rows) + 1] - firstTransition[row];
  }

  /** 行の最初の手。 */
  public int firstAction(int row) {
    return firstAction[Objects.checkIndex(row, rows)];
  }

  /** 行の手の数。 */
  public int actions(int row) {
    return firstAction[Objects.checkIndex(row, rows) + 1] - firstAction[row];
  }

  /**
   * 領域を順に並べ、末尾の位置を返す。
   *
   * @param offsets 領域の先頭を書く所。要らなければ null
   */
  private static int layout(
      InputFormat format,
      int[] elementBytes,
      int rows,
      int events,
      int transitions,
      int actions,
      int[] offsets) {
    int cursor = 0;
    for (Tensor tensor : TENSORS) {
      cursor = Math.ceilDiv(cursor, TENSOR_ALIGNMENT) * TENSOR_ALIGNMENT;
      if (offsets != null) offsets[tensor.ordinal()] = cursor;
      int elements = count(format, tensor.axis(), rows, events, transitions, actions);
      cursor = Math.addExact(cursor, Math.multiplyExact(elements, elementBytes[tensor.ordinal()]));
    }
    return cursor;
  }

  /** 行・イベント・遷移・手の数から、軸の要素の数を求める。 */
  public static int count(
      InputFormat format, Axis axis, int rows, int events, int transitions, int actions) {
    return switch (axis) {
      case ROW -> rows;
      case SEAT -> format.seats() * rows;
      case TILE -> format.tiles() * rows;
      case EVENT -> events;
      case TOKEN -> format.fixedTokens() * rows + events;
      case TRANSITION -> transitions;
      case ACTION -> actions;
    };
  }

  /** 領域ごとの、軸の要素 1 つあたりのバイト数。 */
  private static int[] elementBytes(InputFormat format) {
    int[] bytes = new int[TENSORS.length];
    for (Tensor tensor : TENSORS) {
      bytes[tensor.ordinal()] = format.width(tensor) * tensor.element().bytes();
    }
    return bytes;
  }

  private void requireOpen() {
    if (bytes != OPEN) throw new IllegalStateException("The batch is sealed");
  }

  private void requireSealed() {
    if (bytes == OPEN) throw new IllegalStateException("The batch is not sealed");
  }
}
