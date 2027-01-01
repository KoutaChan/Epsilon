package com.epsilon.prism.model;

import ai.djl.nn.Parameter;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputFormat;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.stream.IntStream;

/**
 * カーネルが読む、トークンの種類 1 つの埋め込みの表。
 *
 * <p>埋め込む列をいくつかの組に分け、組の値の全ての組み合わせに対して「埋め込みを引いて射影する」計算の和を前もって求めておく。カーネルは組ごとに 1 行を引いて足す。
 */
final class EmbeddingTables {

  private static final int MAX_TABLES = 8;
  private static final int MAX_MEMBERS = 8;

  /** 表 1 つの行の数の上限。組の数が {@link #MAX_TABLES} に収まる、最も小さいものを使う。 */
  private static final int[] ROW_LIMITS = {1024, 2048, 4096, 8192};

  /** 埋め込まない列の読み元。順は、カーネルの読み元の番号と同じ。 */
  private enum Source {
    FLAG,
    SCALAR,
    EXACT
  }

  /**
   * 1 つの表を引く列の組。行の番号は、列の値にストライドを掛けた和。
   *
   * @param members 埋め込む列の番号。昇順
   */
  private record Group(int[] members, int[] strides, int rows) {}

  private final FieldPack pack;
  private final int[] sections;
  private final int scalars;
  private final int exacts;
  private final List<Group> groups;

  private EmbeddingTables(
      InputFormat format, FieldPack pack, Tensor category, Tensor scalar, Tensor exact) {
    this.pack = pack;
    sections = new int[] {category.ordinal(), section(scalar), section(exact)};
    scalars = scalar == null ? 0 : format.width(scalar);
    exacts = exact == null ? 0 : format.width(exact);
    groups = groups(pack.vocabularies());
  }

  static EmbeddingTables of(InputFormat format, TokenType type) {
    return new EmbeddingTables(format, type.pack(format), type.category(), type.scalar(), null);
  }

  static EmbeddingTables ofTransitions(InputFormat format) {
    return new EmbeddingTables(
        format,
        FieldPack.of(format).transition(),
        Tensor.TRANSITION_CATEGORY,
        Tensor.TRANSITION_SCALAR,
        Tensor.DISCARD_EXACT);
  }

  private static int section(Tensor tensor) {
    return tensor == null ? -1 : tensor.ordinal();
  }

  /** 値の種類の多い列から順に、行の数が上限に収まる最初の組に入れる。 */
  private static List<Group> groups(int[] vocabularies) {
    int[] order =
        IntStream.range(0, vocabularies.length)
            .boxed()
            .sorted(Comparator.comparingInt((Integer column) -> -vocabularies[column]))
            .mapToInt(Integer::intValue)
            .toArray();
    for (int limit : ROW_LIMITS) {
      List<List<Integer>> members = new ArrayList<>();
      List<Integer> rows = new ArrayList<>();
      for (int column : order) {
        int group = 0;
        while (group < members.size()
            && (members.get(group).size() == MAX_MEMBERS
                || rows.get(group) * vocabularies[column] > limit)) {
          group++;
        }
        if (group == members.size()) {
          members.add(new ArrayList<>());
          rows.add(1);
        }
        members.get(group).add(column);
        rows.set(group, rows.get(group) * vocabularies[column]);
      }
      if (members.size() <= MAX_TABLES) {
        return members.stream().map(columns -> group(columns, vocabularies)).toList();
      }
    }
    throw new IllegalStateException("The embedding needs more than " + MAX_TABLES + " tables");
  }

  private static Group group(List<Integer> columns, int[] vocabularies) {
    int[] members = columns.stream().mapToInt(Integer::intValue).sorted().toArray();
    int[] strides = new int[members.length];
    int rows = 1;
    for (int m = 0; m < members.length; m++) {
      strides[m] = rows;
      rows *= vocabularies[members[m]];
    }
    return new Group(members, strides, rows);
  }

  /** 表の形と、入力の読む所を宣言する。 */
  void declare(IntStream.Builder out) {
    for (int section : sections) out.add(section);
    out.add(groups.size());
    long[] embedded = pack.embeddedColumns();
    for (Group group : groups) {
      out.add(group.rows()).add(group.members().length);
      for (int m = 0; m < group.members().length; m++) {
        out.add((int) embedded[group.members()[m]]).add(group.strides()[m]);
      }
    }
    long[] flags = pack.flagColumns();
    out.add(flags.length + scalars + exacts);
    for (long flag : flags) out.add(dense(Source.FLAG, (int) flag));
    for (int column = 0; column < scalars; column++) out.add(dense(Source.SCALAR, column));
    for (int column = 0; column < exacts; column++) out.add(dense(Source.EXACT, column));
  }

  private static int dense(Source source, int column) {
    return source.ordinal() << 16 | column;
  }

  /**
   * 表を書く。
   *
   * @param table 埋め込み [語彙の合計, 次元]
   * @param project 埋め込みと、埋め込まない列をつなげた物の射影 [H, 入力の幅]
   * @param fold 表に折り込む射影。折り込まないなら null
   */
  void write(WeightWriter out, Parameter table, Parameter project, Parameter bias, Fold fold) {
    float[] entries = WeightWriter.rounded(table);
    float[] weight = WeightWriter.rounded(project);
    int dimension = (int) table.getShape().get(1);
    int hidden = (int) project.getShape().get(0);
    int inputs = (int) project.getShape().get(1);

    for (Group group : groups) {
      float[] rows = rows(group, entries, weight, dimension, hidden, inputs);
      out.vector(rows);
      if (fold != null) out.vector(fold.apply(rows));
    }

    int embedded = pack.embeddedColumns().length * dimension;
    int[] units = pack.flagUnits();
    var dense = new float[(inputs - embedded) * hidden];
    for (int k = 0; k < inputs - embedded; k++) {
      // カーネルは列の値をそのまま読むので、値の刻みは重みの方で割る。
      int unit = k < units.length ? units[k] : 1;
      for (int h = 0; h < hidden; h++) {
        dense[k * hidden + h] = WeightWriter.round(weight[h * inputs + embedded + k] / unit);
      }
    }
    out.matrix(dense);
    float[] shift = WeightWriter.rounded(bias);
    out.vector(shift);
    if (fold != null) out.vector(fold.apply(dense), fold.apply(shift), fold.bias());
  }

  /** 組の表の行 [行, H]。 */
  private float[] rows(
      Group group, float[] entries, float[] weight, int dimension, int hidden, int inputs) {
    var rows = new float[group.rows() * hidden];
    for (int m = 0; m < group.members().length; m++) {
      int column = group.members()[m];
      int vocabulary = pack.vocabularies()[column];
      float[] projected = new float[vocabulary * hidden];
      for (int value = 0; value < vocabulary; value++) {
        int entry = (pack.offsets()[column] + value) * dimension;
        for (int h = 0; h < hidden; h++) {
          float sum = 0;
          for (int k = 0; k < dimension; k++) {
            sum += weight[h * inputs + column * dimension + k] * entries[entry + k];
          }
          projected[value * hidden + h] = sum;
        }
      }
      for (int row = 0; row < group.rows(); row++) {
        int value = row / group.strides()[m] % vocabulary;
        for (int h = 0; h < hidden; h++) {
          rows[row * hidden + h] += projected[value * hidden + h];
        }
      }
    }
    return rows;
  }
}
