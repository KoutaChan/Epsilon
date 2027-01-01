package com.epsilon.prism.model;

import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputFormat;

/**
 * トークンの型。行の中のトークンは宣言の順に並び、イベントは公開された順に続く。局・席・牌のトークンは全ての行にあり、候補の層のキー（{@link
 * InputFormat.Keys}）と同じ順に並ぶ。
 */
public enum TokenType {
  /** 局。行に 1 個。 */
  ROUND(Tensor.ROUND_CATEGORY, Tensor.ROUND_SCALAR, 16, "G"),
  /** 席。自分から見た席の順に、席の数だけ並ぶ。 */
  SEAT(Tensor.SEAT_CATEGORY, Tensor.SEAT_SCALAR, 16, "P"),
  /** 牌。並べ替えた色の順に、牌の種類の数だけ並ぶ。 */
  TILE(Tensor.TILE_CATEGORY, null, 8, "T"),
  /** 公開のイベント。行に 0 個以上。 */
  EVENT(Tensor.EVENT_CATEGORY, Tensor.EVENT_SCALAR, 8, "E");

  private final Tensor category;
  private final Tensor scalar;
  private final int dimension;
  private final String suffix;

  TokenType(Tensor category, Tensor scalar, int dimension, String suffix) {
    this.category = category;
    this.scalar = scalar;
    this.dimension = dimension;
    this.suffix = suffix;
  }

  public Tensor category() {
    return category;
  }

  /** 数値の入力の領域。数値を持たない型では null。 */
  public Tensor scalar() {
    return scalar;
  }

  /** 埋め込みの次元。 */
  public int dimension() {
    return dimension;
  }

  /** パラメーターの名前の接尾辞。 */
  public String suffix() {
    return suffix;
  }

  /** この型のフィールドの並べ方。 */
  public FieldPack pack(InputFormat format) {
    return FieldPack.of(format).of(this);
  }

  /** 1 行あたりの決まった個数。イベントは数が決まらないので 0。 */
  public int perRow(InputFormat format) {
    return switch (this) {
      case ROUND -> 1;
      case SEAT -> format.seats();
      case TILE -> format.tiles();
      case EVENT -> 0;
    };
  }

  /** 行の中で、この型の最初のトークンがある位置。 */
  public int first(InputFormat format) {
    return switch (this) {
      case ROUND -> 0;
      case SEAT -> 1;
      case TILE -> 1 + format.seats();
      case EVENT -> format.fixedTokens();
    };
  }

  /** 埋め込みの入力の幅。 */
  int inputWidth(InputFormat format) {
    return pack(format).inputWidth(dimension, scalar == null ? 0 : format.width(scalar));
  }
}
