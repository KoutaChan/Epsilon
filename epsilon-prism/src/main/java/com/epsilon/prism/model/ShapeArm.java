package com.epsilon.prism.model;

/** 設定と fit-cohorts で選べるネットワークの形。 */
public enum ShapeArm {
  /** 型ごとの FFN を持たない形（H 256・F 512・G 256、深さは選べる）。 */
  V2(PrismShape.standard()),
  /** 型ごとの FFN を持つ形（局・席の FFN 1536、候補層の 2 段目あり）。 */
  V3(new PrismShape.V3(256, 512, 512, 768, 1536, 1024, true)),
  /** 盤の 4 段と、全トークンの双方向の Attention を持つ形（{@link PrismShape.V4} の既定の幅・深さ・FFN の幅）。 */
  V4(new PrismShape.V4()),
  /** {@link #V4} の、隠れ状態の幅を 384 にした形。 */
  V4_H384(new PrismShape.V4(384, PrismShape.DEFAULT_DEPTH, 1536, 1536)),
  /** {@link #V4} の、隠れ状態の幅を 512、幹の層と候補層の FFN の幅を 2048 にした形。 */
  V4_H512(new PrismShape.V4(512, PrismShape.DEFAULT_DEPTH, 2048, 2048));

  /** V3 で始まるアームの深さ。 */
  public static final int V3_DEPTH = PrismShape.V3.DEPTH;

  private final PrismShape.TokenTrunk fixed;

  /** 設定や学習時にバックボーンの深さを選べるアーム。 */
  public boolean selectableDepth() {
    return this == V2;
  }

  ShapeArm(PrismShape.TokenTrunk fixed) {
    this.fixed = fixed;
  }

  /** 深さを指定せずに選んだ形。V2 は既定の深さを使う。 */
  public PrismShape shape() {
    return fixed;
  }

  /** トークンの幹の深さを指定した形。 */
  public PrismShape.TokenTrunk shape(int depth) {
    if (selectableDepth()) {
      return PrismShape.standard(depth);
    }
    if (depth != fixed.depth()) {
      throw new IllegalArgumentException(this + " needs depth " + fixed.depth() + ", got " + depth);
    }
    return fixed;
  }
}
