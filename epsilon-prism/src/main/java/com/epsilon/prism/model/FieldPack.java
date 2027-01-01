package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.util.Preconditions;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.TokenLayout;
import java.nio.IntBuffer;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.stream.IntStream;

/**
 * トークン 1 種類の列を、埋め込みの射影の入力に並べる。
 *
 * <p>多くの列は、値ごとの埋め込みの表を引く。2 値と段階の列は表を引かず、値を刻みで割った数値のまま使う。入力は、引いた埋め込みを列の順に並べ、その後に、2 値・段階の列、
 * 呼び出し側が渡す数値の順に続ける。
 */
public final class FieldPack {

  /** 入力の形式ごとの並べ方。 */
  private static final Map<InputFormat, Packs> PACKS = new ConcurrentHashMap<>();

  /**
   * 1 つの入力の形式の並べ方。局・席・牌・イベントのトークンに 1 つずつと、遷移に 1 つを持つ。
   */
  public record Packs(
      FieldPack round, FieldPack seat, FieldPack tile, FieldPack event, FieldPack transition) {

    /** 全ての並べ方（宣言の順）。 */
    List<FieldPack> all() {
      return List.of(round, seat, tile, event, transition);
    }

    /** トークンの型に対応する並べ方。 */
    FieldPack of(TokenType type) {
      return switch (type) {
        case ROUND -> round;
        case SEAT -> seat;
        case TILE -> tile;
        case EVENT -> event;
      };
    }
  }

  /**
   * 送った列の添字。
   *
   * @param embedded 埋め込む列 [k]（INT64）
   * @param offsets 埋め込む列ごとの名前空間の先頭 [1, k]（INT32）
   * @param flags 2 値・段階の列 [m]（INT64）
   * @param scales 2 値・段階の列ごとに掛ける、刻みの逆数 [m]（FP32）。段階の列が無ければ null
   */
  record Columns(
      Staging.Section embedded,
      Staging.Section offsets,
      Staging.Section flags,
      Staging.Section scales) {}

  private final long[] embedded;
  private final int[] vocabularies;
  private final int[] offsets;
  private final long[] flags;
  private final int[] units;
  private final float[] scales;
  private final int tableRows;

  private FieldPack(TokenLayout<?> layout) {
    int[] columns = columns(layout, false);
    int[] dense = columns(layout, true);
    int[] vocabulary = layout.columnVocabularies();
    int[] offset = layout.columnOffsets();
    embedded = Arrays.stream(columns).asLongStream().toArray();
    vocabularies = Arrays.stream(columns).map(column -> vocabulary[column]).toArray();
    offsets = Arrays.stream(columns).map(column -> offset[column]).toArray();
    flags = Arrays.stream(dense).asLongStream().toArray();
    units = Arrays.stream(dense).map(layout::unit).toArray();
    tableRows = layout.tableSize();
    if (Arrays.stream(units).allMatch(unit -> unit == 1)) {
      scales = null;
    } else {
      scales = new float[units.length];
      for (int i = 0; i < units.length; i++) scales[i] = 1f / units[i];
    }
  }

  private static int[] columns(TokenLayout<?> layout, boolean dense) {
    return IntStream.range(0, layout.width())
        .filter(column -> layout.coding(column).dense() == dense)
        .toArray();
  }

  /** 入力の形式の並べ方。最初に呼んだ時に作り、後は同じ物を返す。 */
  public static Packs of(InputFormat format) {
    return PACKS.computeIfAbsent(
        format,
        f ->
            new Packs(
                new FieldPack(f.round()),
                new FieldPack(f.seat()),
                new FieldPack(f.tile()),
                new FieldPack(f.event()),
                new FieldPack(f.transition())));
  }

  /** 列の添字を staging に載せる。 */
  Columns stage(Staging staging) {
    return new Columns(
        staging.add(embedded, new Shape(embedded.length)),
        staging.add(offsets, new Shape(1, offsets.length)),
        staging.add(flags, new Shape(flags.length)),
        scales == null ? null : staging.add(scales, new Shape(scales.length)));
  }

  /** 表の行の数。 */
  public int tableRows() {
    return tableRows;
  }

  /** 埋め込む列。転送に載せる値で、書き換えてはならない。 */
  public long[] embeddedColumns() {
    return embedded;
  }

  /** 埋め込む列ごとの、値の種類の数。 */
  int[] vocabularies() {
    return vocabularies;
  }

  /** 埋め込む列ごとの、値 0 が引く表の行。 */
  int[] offsets() {
    return offsets;
  }

  /** 2 値・段階の列。転送に載せる値で、書き換えてはならない。 */
  public long[] flagColumns() {
    return flags;
  }

  /** 2 値・段階の列ごとの刻み。2 値の列では 1。 */
  public int[] flagUnits() {
    return units;
  }

  /** native に渡す並びで、埋め込む列、その名前空間の先頭、2 値・段階の列を、それぞれ limit 個分の場所に書く。 */
  public void write(IntBuffer target, int limit) {
    write(target, columns(embedded), limit);
    write(target, offsets, limit);
    write(target, columns(flags), limit);
  }

  /** 値を書き、limit 個分だけ進める。余った場所は変えない。 */
  public static void write(IntBuffer target, int[] values, int limit) {
    Preconditions.checkArgument(values.length <= limit, "Too many token fields");
    int next = target.position() + limit;
    target.put(values).position(next);
  }

  private static int[] columns(long[] values) {
    return Arrays.stream(values).mapToInt(Math::toIntExact).toArray();
  }

  /**
   * 並べた入力の幅。
   *
   * @param dimension 埋め込みの次元
   * @param scalars 呼び出し側が足す数値の列の数
   */
  int inputWidth(int dimension, int scalars) {
    return embedded.length * dimension + flags.length + scalars;
  }

  /**
   * [N, フィールド] の値から、[N, 埋め込み × d + フラグ + 数値] の入力を作る。
   *
   * @param category フィールドの値 [N, フィールド]（UINT8）
   * @param columns この並べ方の列の添字
   * @param table 埋め込みの表 [表の行, d]（計算の型）
   * @param scalars 後ろに足す数値 [N, k]（計算の型）。無くてもよい
   */
  NDArray pack(NDArray category, Columns columns, NDArray table, NDArray... scalars) {
    NDArray values = category.toType(DataType.INT32, false);
    NDArray ids = values.get(new NDIndex(":, {}", columns.embedded().array()));
    NDList features = new NDList(scalars.length + 1);
    NDArray flags = values.get(new NDIndex(":, {}", columns.flags().array()));
    features.add(
        columns.scales() == null
            ? flags.toType(table.getDataType(), false)
            : flags
                .toType(DataType.FLOAT32, false)
                .mul(columns.scales().array())
                .toType(table.getDataType(), false));
    features.addAll(new NDList(scalars));
    NDArray dense = features.size() == 1 ? features.get(0) : NDArrays.concat(features, 1);
    return NDArrays.embeddingFeaturePack(ids, columns.offsets().array(), table, dense);
  }
}
