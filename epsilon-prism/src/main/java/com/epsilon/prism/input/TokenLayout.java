package com.epsilon.prism.input;

import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.rules.Vocabulary;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/**
 * フィールドの enum から、トークンの列と埋め込みの名前空間を一度だけ作る。入力のライター、ネットワーク、推論カーネルの表はどれもこれを引き、
 * オフセットを手で並べない。
 *
 * <p>列はフィールドの宣言の順に置き、繰り返しのあるフィールドは繰り返しの数だけ列を続ける。名前空間は列ごとの語彙の累積和で、列 c の値 v
 * は埋め込みの表の {@code columnOffsets()[c] + v} 行を引く。列にも名前空間にも、隙間や重なりはない。
 *
 * <p>入力の機能が足すフィールド（{@link FieldSpec.BoundedField#feature}）は、その機能を持つ形式でだけ置く。基本のフィールドより後に宣言
 * するので、基本のフィールドの列と名前空間は機能を足しても動かない。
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

  private TokenLayout(Class<E> type, Variant variant, Set<InputFeature> features) {
    this.type = Objects.requireNonNull(type, "type");
    fields = type.getEnumConstants();
    boolean added = false;
    for (E field : fields) {
      if (field.feature() != null) {
        added = true;
      } else if (added) {
        throw new IllegalStateException(
            type.getSimpleName() + "." + field.name() + " must precede the feature fields");
      }
    }
    present =
        Vocabulary.of(type, variant).constants().stream()
            .filter(field -> field.enabled(features))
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
   * フィールドの enum から配置を作る。
   *
   * @param type フィールドの enum
   * @param <E> フィールドの enum
   * @return 配置
   */
  public static <E extends Enum<E> & FieldSpec.BoundedField> TokenLayout<E> of(
      Class<E> type, Variant variant) {
    return new TokenLayout<>(type, variant, Set.of());
  }

  /**
   * フィールドの enum から、入力の機能が足すフィールドも含めた配置を作る。
   *
   * @param type フィールドの enum
   * @param features 形式が持つ入力の機能
   * @param <E> フィールドの enum
   * @return 配置
   */
  public static <E extends Enum<E> & FieldSpec.BoundedField> TokenLayout<E> of(
      Class<E> type, Variant variant, Set<InputFeature> features) {
    return new TokenLayout<>(type, variant, features);
  }

  /**
   * フィールドの enum を返す。
   *
   * @return フィールドの enum のクラス
   */
  public Class<E> type() {
    return type;
  }

  public List<E> fields() {
    return present;
  }

  public FieldSpec spec(E field) {
    var value = specs[field.ordinal()];
    if (value == null) throw new IllegalArgumentException("Absent input field: " + field);
    return value;
  }

  /**
   * 1 トークンの列の数を返す。
   *
   * @return 列の数
   */
  public int width() {
    return columnVocabulary.length;
  }

  /**
   * 埋め込みの表の行の数（列ごとの語彙の和）を返す。
   *
   * @return 行の数
   */
  public int tableSize() {
    return tableSize;
  }

  /**
   * 繰り返しのないフィールドの列を返す。
   *
   * @param field フィールド
   * @return 列
   * @throws IllegalArgumentException フィールドに繰り返しがあるとき（そのときは {@link #column(Enum, int)} を使う）
   */
  public int column(E field) {
    if (spec(field).repeats() != 1) {
      throw new IllegalArgumentException(type.getSimpleName() + "." + field.name() + " repeats");
    }
    return firstColumn[field.ordinal()];
  }

  /**
   * フィールドの何番目かの繰り返しの列を返す。
   *
   * @param field フィールド
   * @param index 繰り返しの番号（0 始まり）
   * @return 列
   */
  public int column(E field, int index) {
    return firstColumn[field.ordinal()] + Objects.checkIndex(index, spec(field).repeats());
  }

  /**
   * フィールドの何番目かの繰り返しについて、埋め込みの表での先頭の行を返す。値 v は、この行 + v の行を引く。
   *
   * @param field フィールド
   * @param index 繰り返しの番号（0 始まり）
   * @return 表の行
   */
  public int offset(E field, int index) {
    return columnOffset[column(field, index)];
  }

  /**
   * 列ごとの語彙の写しを返す（ネットワークの表と推論カーネルの定数を作るときに使う）。
   *
   * @return 列の順の語彙
   */
  public int[] columnVocabularies() {
    return columnVocabulary.clone();
  }

  /**
   * 列の値の書き方を返す（ネットワークの表と推論カーネルの定数を作るときに使う）。
   *
   * @param column 列
   * @return 書き方
   */
  public FieldSpec.Coding coding(int column) {
    return columnCoding[column];
  }

  /**
   * 列の値の刻みを返す（{@link FieldSpec#unit}）。数値として読む列は、値をこの数で割って読む。
   *
   * @param column 列
   * @return 刻み
   */
  public int unit(int column) {
    return columnUnit[column];
  }

  /**
   * 列ごとの名前空間の先頭の行の写しを返す（ネットワークの表と推論カーネルの定数を作るときに使う）。
   *
   * @return 列の順の表の行
   */
  public int[] columnOffsets() {
    return columnOffset.clone();
  }

  /**
   * 列のフィールドを返す。
   *
   * @param column 列
   * @return フィールド
   */
  public E field(int column) {
    return fields[columnField[column]];
  }

  /**
   * 1 トークン分の値（u8）が、どれも列の語彙の中にあるかを確かめる。行ごとに 1 回呼ぶ。
   *
   * @param values 値を並べた配列
   * @param from このトークンの最初の列の添字
   * @throws IllegalStateException 語彙の外の値があるとき
   */
  public void requireValid(byte[] values, int from) {
    for (int column = 0; column < columnVocabulary.length; column++) {
      int value = values[from + column] & 0xFF;
      if (value >= columnVocabulary[column]) {
        E field = fields[columnField[column]];
        throw new IllegalStateException(
            type.getSimpleName()
                + "."
                + field.name()
                + "["
                + (column - firstColumn[field.ordinal()])
                + "] out of range: "
                + value);
      }
    }
  }
}
