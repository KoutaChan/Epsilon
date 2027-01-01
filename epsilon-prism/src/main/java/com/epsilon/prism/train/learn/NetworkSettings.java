package com.epsilon.prism.train.learn;

import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Range;
import com.epsilon.prism.model.KernelDeclaration;
import com.epsilon.prism.model.PrismShape;

/** 学ぶモデルの形。 */
public record NetworkSettings(
    @Key(doc = "並べて価値を平均するネットワークの数。初期値も比較を読む順も変えて、別々に学ぶ", value = "3")
        @Range(min = 1, max = PrismShape.V4.MAX_NETWORKS)
        int networks,
    @Key(doc = "幹の層の数", value = "2") @Range(min = PrismShape.MIN_DEPTH, max = PrismShape.MAX_DEPTH)
        int depth,
    @Key(doc = "幹の FFN の幅（128 の倍数）", value = "512") int ffn,
    @Key(doc = "候補の層の FFN の幅（128 の倍数）", value = "1536") int candidate,
    @Key(doc = "候補の表現に、局と席の状態との積を足す段の幅（128 の倍数）", value = "256") int product) {

  public NetworkSettings {
    shape(networks, depth, ffn, candidate, product);
  }

  public PrismShape.V4 shape() {
    return shape(networks, depth, ffn, candidate, product);
  }

  private static PrismShape.V4 shape(int networks, int depth, int ffn, int candidate, int product) {
    return new PrismShape.V4(networks, depth, ffn, candidate, product, KernelDeclaration.RIVER);
  }
}
