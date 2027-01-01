package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import com.epsilon.agent.facts.MahjongTileRelation;
import com.epsilon.prism.input.InputBlob.RowColumn;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.InputGeneration;
import java.util.Arrays;
import java.util.IdentityHashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * 1 回の順伝播の添字。行・トークン・手の対応をホストで作って {@link Staging} に載せ、送った後に配列を読む。
 *
 * <p>トークンは、局・席・牌の後に行のイベントを並べ、行の中で最も長いイベントの列に幅をそろえる。幅をそろえた位置の数を S と書く。
 */
public final class BatchIndex {

  /** 入力の形式ごとの、牌の組の関係の種類。 */
  private static final Map<InputFormat, int[]> TILE_RELATIONS = new ConcurrentHashMap<>();

  private final InputFormat format;
  private final int rows;
  private final int maxEvents;

  /** イベントの、[行 × 最大のイベント数] の中の位置。イベントが 1 つも無ければ null。 */
  private final Staging.Section eventSlots;

  /** 関係の属性の、[行 × S] の中の位置。 */
  private final Staging.Section tokenSlots;

  private final Staging.Section tokenMask;
  private final Staging.Section tokenTypes;
  private final Staging.Section tileRelations;
  private final Staging.Section transitionRows;

  /** 牌の近傍の和の行列。盤を持たない形式では null。 */
  private final Staging.Section neighborSums;

  /** 抜きドラの牌だけが 1 の印。抜きドラの無いルールと、盤を持たない形式では null。 */
  private final Staging.Section nukiDora;

  private final Map<FieldPack, FieldPack.Columns> columns = new IdentityHashMap<>();

  /** 手ごとの遷移の組。どの手も自分の遷移を持つ形式だけが持ち、ほかの形式では null。 */
  final SoftmaxGroups actions;

  /** 手の種類ごとの価値の組み立て方。どの手も自分の遷移を持つ形式では null。 */
  final ComposedIndex composed;

  /**
   * 添字を作って載せる。
   *
   * @throws IllegalArgumentException バッチの並びが正しくないとき
   */
  BatchIndex(HostColumns batch, Staging staging) {
    batch.validate();
    format = batch.format();
    rows = batch.rows();
    int longest = 0;
    for (int row = 0; row < rows; row++) {
      longest = Math.max(longest, batch.row(row, RowColumn.EVENTS));
    }
    maxEvents = longest;

    int fixed = format.fixedTokens();
    int tokens = tokens();
    float[] present = new float[rows * tokens];
    long[] eventSlot = new long[batch.events()];
    int[] transitionRow = new int[batch.transitions()];
    for (int row = 0, event = 0; row < rows; row++) {
      int events = batch.row(row, RowColumn.EVENTS);
      Arrays.fill(present, row * tokens, row * tokens + fixed + events, 1);
      for (int i = 0; i < events; i++) eventSlot[event++] = (long) row * maxEvents + i;
      int first = batch.row(row, RowColumn.FIRST_TRANSITION);
      Arrays.fill(transitionRow, first, first + batch.row(row, RowColumn.TRANSITIONS), row);
    }
    int[] types = new int[tokens];
    for (TokenType type : TokenType.values()) {
      Arrays.fill(types, type.first(format), tokens, type.ordinal());
    }
    tokenMask = staging.add(present, new Shape(rows, tokens));
    tokenTypes = staging.add(types, new Shape(tokens));
    eventSlots = maxEvents == 0 ? null : staging.add(eventSlot, new Shape(eventSlot.length));
    tokenSlots = staging.add(tokenSlots(batch), new Shape(rows * fixed + eventSlot.length));
    transitionRows = staging.add(transitionRow, new Shape(transitionRow.length));

    int tiles = format.tiles();
    tileRelations =
        staging.add(
            TILE_RELATIONS.computeIfAbsent(format, InputFormat::tileRelationTable),
            new Shape((long) tiles * tiles));
    for (FieldPack pack : FieldPack.of(format).all()) columns.put(pack, pack.stage(staging));
    if (format.generation() == InputGeneration.V4) {
      float[] sums = TileNeighborhood.sums(format.tileTokens());
      neighborSums = staging.add(sums, new Shape(sums.length / tiles, tiles));
      float[] nuki = BoardFacts.nukiDora(format.tileTokens());
      nukiDora = nuki == null ? null : staging.add(nuki, new Shape(tiles));
    } else {
      neighborSums = null;
      nukiDora = null;
    }
    boolean separate = format.separateDiscards();
    actions = separate ? actions(batch, staging) : null;
    composed = separate ? null : new ComposedIndex(batch, staging);
  }

  /** 関係の属性は、型ごとに全ての行の分を続けて並ぶ。 */
  private long[] tokenSlots(HostColumns batch) {
    long[] slots = new long[rows * format.fixedTokens() + batch.events()];
    int next = 0;
    for (TokenType type : TokenType.values()) {
      for (int row = 0; row < rows; row++) {
        int count =
            type == TokenType.EVENT ? batch.row(row, RowColumn.EVENTS) : type.perRow(format);
        long first = (long) row * tokens() + type.first(format);
        for (int i = 0; i < count; i++) slots[next++] = first + i;
      }
    }
    return slots;
  }

  private static SoftmaxGroups actions(HostColumns batch, Staging staging) {
    var groups = new SoftmaxGroups.Builder(batch.actions());
    for (int action = 0; action < batch.actions(); action++) {
      groups.add(batch.firstTransition(action), batch.transitions(action));
    }
    return groups.build(1, staging);
  }

  int rows() {
    return rows;
  }

  /** 最も長い行のイベントの数。 */
  int maxEvents() {
    return maxEvents;
  }

  /** 幅をそろえたトークンの数 S。 */
  int tokens() {
    return format.fixedTokens() + maxEvents;
  }

  /** トークンのある位置で 1 の印 [行, S]（FP32）。 */
  NDArray tokenMask() {
    return tokenMask.array();
  }

  /** 位置ごとの、トークンの型（{@link TokenType}）の番号 [S]（INT32）。 */
  NDArray tokenTypes() {
    return tokenTypes.array();
  }

  /** 牌のトークンの組ごとの、関係の種類（{@link MahjongTileRelation}）の番号 [牌 × 牌]（INT32）。 */
  NDArray tileRelations() {
    return tileRelations.array();
  }

  /**
   * 2 つの牌の、関係の種類の番号 + 1（INT32）。どちらかの牌が無ければ 0。
   *
   * @param first 牌のトークンの番号 + 1（INT32）。無ければ 0
   * @param second 形を合わせて組にする、もう 1 つの牌
   */
  NDArray related(NDArray first, NDArray second) {
    NDArray pair = first.sub(1).maximum(0).mul(format.tiles()).add(second.sub(1).maximum(0));
    NDArray both = first.gt(0).logicalAnd(second.gt(0));
    return NDArrays.gatherRows(tileRelations.array(), pair.reshape(-1))
        .reshape(pair.getShape())
        .add(1)
        .mul(both.toType(DataType.INT32, false));
  }

  /** 遷移の行 [遷移]（INT32）。 */
  NDArray transitionRows() {
    return transitionRows.array();
  }

  /** 牌の近傍の和の行列 {@link TileNeighborhood#sums}（FP32）。 */
  NDArray neighborSums() {
    return neighborSums.array();
  }

  /** 抜きドラの牌だけが 1 の印 [牌]（FP32）。抜きドラの無いルールでは null。 */
  NDArray nukiDora() {
    return nukiDora == null ? null : nukiDora.array();
  }

  FieldPack.Columns columns(FieldPack pack) {
    return columns.get(pack);
  }

  /** 行をまたいで詰めたイベント [イベント, 幅] を、行ごとに並べる [行, 最大のイベント数, 幅]。イベントの無い位置は 0。 */
  NDArray pad(NDArray events) {
    return NDArrays.scatterRows(events, eventSlots.array(), (long) rows * maxEvents)
        .reshape(rows, maxEvents, -1);
  }

  /** 関係の属性の列 [トークン] を、トークンの位置に並べる [行, S]。トークンの無い位置は 0。 */
  NDArray place(NDArray attribute) {
    return NDArrays.scatterRows(attribute, tokenSlots.array(), (long) rows * tokens())
        .reshape(rows, tokens());
  }
}
