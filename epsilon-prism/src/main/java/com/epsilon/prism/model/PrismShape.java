package com.epsilon.prism.model;

import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.InputGeneration;

/**
 * ネットワークの形。model.json に保存し、開くときに重みと照合する。
 *
 * <p>どの形も、局・席・牌とイベントのトークンを幹の層に通し、手から移る先（遷移）ごとに候補の層で局面を読み、手の価値を出す。Attention の幅は H/2、
 * ヘッドの幅は {@link #HEAD_WIDTH} で、RMSNorm の ε は幅に反比例する。
 */
public sealed interface PrismShape permits PrismShape.Composed, PrismShape.V4 {

  /** Attention の 1 ヘッドの幅。 */
  int HEAD_WIDTH = 16;

  /** 幹の層の数の範囲。 */
  int MIN_DEPTH = 2;

  int MAX_DEPTH = 4;

  /** カーネルに宣言できる幅の上限。 */
  int MAX_WIDTH = 1 << 14;

  /** FFN の幅の刻み。 */
  int FFN_STEP = 128;

  /** 並べて価値を平均するネットワークの数。 */
  default int networks() {
    return 1;
  }

  /** 隠れ状態の幅 H。 */
  int hidden();

  /** 幹の層の数。 */
  int depth();

  /** 候補の層の FFN の幅。 */
  int candidate();

  /** この形のネットワークが読む入力の形式。 */
  InputFormat format(Variant variant);

  /** Attention の幅 A。 */
  default int attention() {
    return hidden() / 2;
  }

  /** Attention のヘッドの数。 */
  default int heads() {
    return attention() / HEAD_WIDTH;
  }

  /** RMSNorm の ε。 */
  default double epsilon() {
    return 1e-5 * 256 / hidden();
  }

  /** 残差を足す出口の初期値の倍率。幹の 1 層は出口を 2 つ持つ。 */
  default double residualScale() {
    return 1 / Math.sqrt(2 * depth());
  }

  /** 打牌の値とゲートの差から、手の種類ごとに価値を組み立てる形。 */
  sealed interface Composed extends PrismShape permits V2, V3 {

    /** 全てのトークンを更新する層の FFN の幅。 */
    int ffn();

    /** 価値の頭の隠れ層の幅。 */
    int gate();

    @Override
    default InputFormat format(Variant variant) {
      return InputFormat.of(variant, InputGeneration.V2);
    }
  }

  /**
   * 最後の層だけが局・席・牌を更新し、ほかの層は全てのトークンを更新する形。
   *
   * @param hidden 隠れ状態の幅 H（32 の倍数）
   * @param ffn 幹と候補の層の FFN の幅
   * @param gate 価値の頭の隠れ層の幅
   * @param depth 幹の層の数
   */
  record V2(int hidden, int ffn, int gate, int depth) implements Composed {

    public V2 {
      requireComposed(hidden, gate);
      requireStep("ffn", ffn, FFN_STEP);
      requireDepth(depth);
    }

    @Override
    public int candidate() {
      return ffn;
    }
  }

  /**
   * 最初の層だけがイベントも更新し、残りの層では局・席と牌が別々の FFN を通る形。候補の層の後に、イベントも読み直す段を持つ。
   *
   * @param hidden 隠れ状態の幅 H（32 の倍数）
   * @param ffn 最初の層の FFN の幅
   * @param gate 価値の頭の隠れ層の幅
   * @param tile 牌の FFN の幅
   * @param context 局と席の FFN の幅
   * @param candidate 候補の層の FFN の幅
   */
  record V3(int hidden, int ffn, int gate, int tile, int context, int candidate)
      implements Composed {

    /** 幹の層の数。 */
    static final int DEPTH = 3;

    public V3 {
      requireComposed(hidden, gate);
      requireStep("ffn", ffn, FFN_STEP);
      requireStep("tile", tile, FFN_STEP);
      requireStep("context", context, FFN_STEP);
      requireStep("candidate", candidate, FFN_STEP);
    }

    @Override
    public int depth() {
      return DEPTH;
    }
  }

  /**
   * 同じ形のネットワークを並べ、手の価値を平均する形。並べたネットワークは、入力から価値まで重みを共有しない。
   *
   * <p>1 本のネットワークは、遷移ごとに価値を 1 つ出し、手の遷移の価値を混ぜる。幹はイベントを更新せず、牌の近傍の和と、相手ごとの河の盤を持つ。
   *
   * @param networks 並べるネットワークの数
   * @param depth 幹の層の数
   * @param ffn 幹の層の FFN の幅
   * @param candidate 候補の層の FFN の幅
   * @param product 遷移の表現に、局と席の状態との積を足す段の幅
   * @param river 捨てる牌の所の河の盤の値と、相手の席の状態を掛ける幅
   */
  record V4(int networks, int depth, int ffn, int candidate, int product, int river)
      implements PrismShape {

    /** 隠れ状態の幅。 */
    public static final int HIDDEN = 256;

    /** 並べられるネットワークの数の上限。 */
    public static final int MAX_NETWORKS = 16;

    public V4 {
      if (networks < 1 || networks > MAX_NETWORKS) {
        throw new IllegalArgumentException(
            "networks must be 1 to " + MAX_NETWORKS + ": " + networks);
      }
      requireDepth(depth);
      requireStep("ffn", ffn, FFN_STEP);
      requireStep("candidate", candidate, FFN_STEP);
      requireStep("product", product, 128);
      requireStep("river", river, HEAD_WIDTH);
    }

    @Override
    public int hidden() {
      return HIDDEN;
    }

    @Override
    public InputFormat format(Variant variant) {
      return InputFormat.of(variant, InputGeneration.V4);
    }
  }

  private static void requireComposed(int hidden, int gate) {
    requireStep("hidden", hidden, 2 * HEAD_WIDTH);
    requireStep("gate", gate, 64);
    // ゲートの重みは 3 つの隠れ状態を横に並べた行列で、FP32 のバイト数が int に収まる必要がある。
    if (3L * hidden * gate * Float.BYTES > Integer.MAX_VALUE) {
      throw new IllegalArgumentException("Gate matrix too large: " + gate + " by " + 3 * hidden);
    }
  }

  private static void requireDepth(int depth) {
    if (depth < MIN_DEPTH || depth > MAX_DEPTH) {
      throw new IllegalArgumentException(
          "depth must be " + MIN_DEPTH + " to " + MAX_DEPTH + ": " + depth);
    }
  }

  private static void requireStep(String name, int width, int step) {
    if (width <= 0 || width > MAX_WIDTH || width % step != 0) {
      throw new IllegalArgumentException(
          name + " must be a multiple of " + step + " in 1.." + MAX_WIDTH + ": " + width);
    }
  }
}
