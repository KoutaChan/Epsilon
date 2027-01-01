package com.epsilon.prism.input;

import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.rules.Vocabulary;
import java.util.List;
import java.util.Objects;

/**
 * フィールドの enum から、トークンの列と埋め込みの名前空間を一度だけ作る。入力のライター、ネットワーク、推論カーネルの表はどれもこれを引き、
 * オフセットを手で並べない。
 *
 * <p>列はフィールドの宣言の順に置き、繰り返しのあるフィールドは繰り返しの数だけ列を続ける。名前空間は列ごとの語彙の累積和で、列 c の値 v
 * は埋め込みの表の {@code columnOffsets()[c] + v} 行を引く。列にも名前空間にも、隙間や重なりはない。
 *
 * <p>片方の入力の世代だけが持つフィールド（{@link FieldSpec.BoundedField#generation}）は、その世代の形式でだけ列を持つ。
 *
 * <p>作った後は変わらないので、複数のスレッドから読んでよい。列を引くメソッドはメモリを割り当てない。
 *
 * @param <E> フィールドの enum
 */
public final class TokenLayout<E extends Enum<E> & FieldSpec.BoundedField> {

  private final Class<E> type;
  private final E[] fields;
  private final List<E> present;
  private final FieldSpec[] specs;
  private final int[] firstColumn;
  private final int[] columnField;
  private final int[] columnVocabulary;
  private final int[] columnOffset;
  private final FieldSpec.Coding[] columnCoding;
  private final int[] columnUnit;
  private final int tableSize;

  private TokenLayout(Class<E> type, Variant variant, InputGeneration generation) {
    this.type = Objects.requireNonNull(type, "type");
    fields = type.getEnumConstants();
    present =
        Vocabulary.of(type, variant).constants().stream()
            .filter(field -> field.in(generation))
            .toList();
    specs = new FieldSpec[fields.length];
    firstColumn = new int[fields.length];
    int columns = 0;
    for (E field : present) {
      specs[field.ordinal()] = field.spec(variant);
      firstColumn[field.ordinal()] = columns;
      columns = Math.addExact(columns, spec(field).repeats());
    }
    columnField = new int[columns];
    columnVocabulary = new int[columns];
    columnOffset = new int[columns];
    columnCoding = new FieldSpec.Coding[columns];
    columnUnit = new int[columns];
    int column = 0;
    int offset = 0;
    for (E field : present) {
      FieldSpec spec = spec(field);
      for (int repeat = 0; repeat < spec.repeats(); repeat++, column++) {
        columnField[column] = field.ordinal();
        columnVocabulary[column] = spec.vocabulary();
        columnOffset[column] = offset;
        columnCoding[column] = spec.coding();
        columnUnit[column] = spec.unit();
        offset = Math.addExact(offset, spec.vocabulary());
      }
    }
    tableSize = offset;
  }

  /**
   * フィールドの enum から、ルールと入力の世代の配置を作る。
   *
   * @param type フィールドの enum
   * @param <E> フィールドの enum
   */
  static <E extends Enum<E> & FieldSpec.BoundedField> TokenLayout<E> of(
      Class<E> type, Variant variant, InputGeneration generation) {
    return new TokenLayout<>(type, variant, generation);
  }

  /** フィールドの enum。 */
  public Class<E> type() {
    return type;
  }

  /** この形式が持つフィールド。宣言の順。 */
  public List<E> fields() {
    return present;
  }

  /** @throws IllegalArgumentException この形式に無いフィールド */
  public FieldSpec spec(E field) {
    var value = specs[field.ordinal()];
    if (value == null) throw new IllegalArgumentException("Absent input field: " + field);
    return value;
  }

  /** 1 トークンの列の数。 */
  public int width() {
    return columnVocabulary.length;
  }

  /** 埋め込みの表の行の数。列ごとの語彙の和。 */
  public int tableSize() {
    return tableSize;
  }

  /**
   * 繰り返しのないフィールドの列。
   *
   * @throws IllegalArgumentException フィールドに繰り返しがある。その時は {@link #column(Enum, int)} を使う
   */
  public int column(E field) {
    if (spec(field).repeats() != 1) {
      throw new IllegalArgumentException(type.getSimpleName() + "." + field.name() + " repeats");
    }
    return firstColumn[field.ordinal()];
  }

  /**
   * フィールドの繰り返しの 1 つの列。
   *
   * @param index 繰り返しの番号。0 から数える
   */
  public int column(E field, int index) {
    return firstColumn[field.ordinal()] + Objects.checkIndex(index, spec(field).repeats());
  }

  /** 列ごとの、値の種類の数。 */
  public int[] columnVocabularies() {
    return columnVocabulary.clone();
  }

  /** 列の値の書き方。 */
  public FieldSpec.Coding coding(int column) {
    return columnCoding[column];
  }

  /** 列の値の刻み（{@link FieldSpec#unit}）。数値として読む列は、値をこの数で割って読む。 */
  public int unit(int column) {
    return columnUnit[column];
  }

  /** 列ごとの、名前空間の先頭の行。値 v は、この行 + v の行を引く。 */
  public int[] columnOffsets() {
    return columnOffset.clone();
  }

  /** 列のフィールド。 */
  public E field(int column) {
    return fields[columnField[column]];
  }
}
