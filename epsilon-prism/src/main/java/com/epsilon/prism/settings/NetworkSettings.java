package com.epsilon.prism.settings;

import com.epsilon.agent.settings.Case;
import com.epsilon.agent.settings.Choice;
import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Range;
import com.epsilon.prism.model.PrismShape;
import com.epsilon.prism.model.ShapeArm;

/** ゼロから学習するバージョン 1 のネットワークの形。後のバージョンは前のバージョンの形を引き継ぐ。 */
@Choice(key = "shape", doc = "ネットワークの形")
public sealed interface NetworkSettings {

  /** ネットワークの形。 */
  PrismShape shape();

  /**
   * v2 の構造（H 256・F 512・G 256）。
   *
   * @param depth バックボーンの層の数
   */
  @Case("V2")
  record V2(
      @Key(doc = "バックボーンの層の数", value = "2")
          @Range(min = PrismShape.MIN_DEPTH, max = PrismShape.MAX_DEPTH)
          int depth)
      implements NetworkSettings {

    @Override
    public PrismShape shape() {
      return ShapeArm.V2.shape(depth);
    }
  }

  /** トークンの型ごとに FFN を持つ v3 の構造（深さ 3）。 */
  @Case("V3")
  record V3() implements NetworkSettings {

    @Override
    public PrismShape shape() {
      return ShapeArm.V3.shape(ShapeArm.V3_DEPTH);
    }
  }

  /** 盤の 4 段と、全トークンの双方向の Attention を持つ形。 */
  @Case("V4")
  record V4() implements NetworkSettings {
    @Override
    public PrismShape shape() {
      return ShapeArm.V4.shape();
    }
  }

  /** {@code V4} の、隠れ状態の幅を 384 にした形。 */
  @Case("V4_H384")
  record V4H384() implements NetworkSettings {
    @Override
    public PrismShape shape() {
      return ShapeArm.V4_H384.shape();
    }
  }

  /** {@code V4} の、隠れ状態の幅を 512、幹の層と候補層の FFN の幅を 2048 にした形。 */
  @Case("V4_H512")
  record V4H512() implements NetworkSettings {
    @Override
    public PrismShape shape() {
      return ShapeArm.V4_H512.shape();
    }
  }
}
