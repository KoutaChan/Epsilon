package com.epsilon.prism.train.learn;

import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Range;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.model.PrismShape;

/** 1 歩の更新。 */
public record UpdateSettings(
    @Key(doc = "1 歩に使う比較の数", value = "1024") @Range(min = 1, max = 65536) int rows,
    @Key(doc = "逆伝播を 1 度に行う比較の数の上限。小さくすると GPU のメモリが減り、遅くなる", value = "1024")
        @Range(min = 1, max = 4096)
        int bundle,
    @Key(doc = "並べたネットワークの計算を GPU の上で重ねる数の上限。学ぶ中身は変わらない", value = "3") @Range(min = 1, max = 16)
        int streams,
    @Key(doc = "学習率") Rates rates,
    @Key(doc = "Adam") Adam adam) {

  /** 1 歩を分ける逆伝播の数。 */
  public int parts() {
    return Math.ceilDiv(rows, bundle);
  }

  /** 1 度の逆伝播に入る比較の数の最大。 */
  public int partRows() {
    return Math.ceilDiv(rows, parts());
  }

  /**
   * この形のネットワークで、どの局面がそろっても 1 度に逆伝播できるかを確かめる。
   *
   * @throws IllegalArgumentException 分けた後も多すぎるとき
   */
  public void requireFits(PrismShape.V4 shape, InputFormat format) {
    int most = KernelShapes.maxRows(shape, format);
    if (partRows() > most) {
      throw new IllegalArgumentException(
          "update.bundle must be at most " + most + " for these network widths: " + bundle);
    }
  }

  /**
   * 学習率。行列の外の重みは、行列の学習率に倍率を掛ける。倍率は、同じ学習率では行列より歩が小さく出る分を補う。
   *
   * @param actor 打つ価値の頭
   * @param ranks 学習の時だけ使う、最終順位と局の終わり方の頭
   * @param candidate 候補の層から後ろの段
   * @param trunk 埋め込みと幹
   */
  public record Rates(
      @Key(doc = "打つ価値の頭", value = "0.00048") @Range(min = 0, minInclusive = false, max = 1)
          double actor,
      @Key(doc = "学習の時だけ使う、最終順位と局の終わり方の頭", value = "0.00144")
          @Range(min = 0, minInclusive = false, max = 1)
          double ranks,
      @Key(doc = "候補の層から後ろの段", value = "0.00072") @Range(min = 0, minInclusive = false, max = 1)
          double candidate,
      @Key(doc = "埋め込みと幹", value = "0.000432") @Range(min = 0, minInclusive = false, max = 1)
          double trunk,
      @Key(doc = "行列の出力に足すバイアスに掛ける倍率", value = "15.0") @Range(min = 0, minInclusive = false)
          double bias,
      @Key(doc = "埋め込みの表に掛ける倍率", value = "8.0") @Range(min = 0, minInclusive = false) double table,
      @Key(doc = "幹の Attention に掛ける倍率。バイアスには bias に重ねて掛ける", value = "1.1")
          @Range(min = 0, minInclusive = false)
          double attention,
      @Key(doc = "幹の FFN に掛ける倍率。バイアスには bias に重ねて掛ける", value = "2.0")
          @Range(min = 0, minInclusive = false)
          double ffn) {}

  /**
   * 行列の勾配を、その二乗平均の主軸へ回した座標で進める Adam。
   *
   * @param axes 主軸を求め直す間隔（歩の数）
   */
  public record Adam(
      @Key(doc = "勾配の平均の減衰", value = "0.9") @Range(min = 0, max = 1, maxInclusive = false)
          double beta1,
      @Key(doc = "勾配の二乗の平均の減衰", value = "0.998") @Range(min = 0, max = 1, maxInclusive = false)
          double beta2,
      @Key(doc = "分母に足す数", value = "1.6e-7") @Range(min = 1e-30) double epsilon,
      @Key(doc = "行列の主軸を求め直す間隔（歩の数）", value = "512") @Range(min = 1) int axes) {}
}
