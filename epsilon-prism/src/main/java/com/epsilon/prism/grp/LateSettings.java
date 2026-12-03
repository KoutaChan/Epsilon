package com.epsilon.prism.grp;

import com.epsilon.agent.settings.Change;
import com.epsilon.agent.settings.InvalidSetting;
import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Range;

/**
 * 終盤の数え上げ（{@link PhiMode#LATE} と {@link PhiMode#LATE_MERGED}）の設定。次の局がオーラス（南場の最後の局）かそれより後になる
 * 局末だけを、GRP の項目の局の結果のネットワークで数え上げ、ルールで精算する。
 *
 * @param from 数え上げるモードを使い始める反復（0 なら GRP のモードで始める）
 * @param mode その反復から使う、数え上げるモード
 * @param cutoff 数え上げで、確率の積がこれより小さい組を足さない打ち切りの値
 * @param cache 数え上げた卓の Φ を覚えるキャッシュのスロットの数。値には効かない。1 スロットは四人打ちで 40 バイト、三人打ちで 32 バイトなので、
 *     既定の 1,048,576 スロットでは 40 MiB と 32 MiB になる
 */
public record LateSettings(
    @Key(doc = "LATE のモードを使い始める反復（0 なら GRP のモードで始める）", value = "0", change = Change.FIXED)
        @Range(min = 0)
        int from,
    @Key(
            doc =
                "from の反復から使う数え上げのモード。LATE_MERGED は、場の供託を受け取る和了者自身の立直の有無を、" + "打ち切りの値と比べる前に足し合わせる",
            value = "LATE",
            change = Change.FIXED)
        PhiMode mode,
    @Key(doc = "LATE のモードの数え上げで、確率の積がこれより小さい組を足さない打ち切りの値", value = "1e-5", change = Change.FIXED)
        @Range(min = 0, max = 0.01)
        double cutoff,
    @Key(doc = "数え上げた卓の Φ を覚えるキャッシュのスロットの数", value = "1048576", change = Change.MACHINE)
        @Range(min = 1, max = MAX_CACHE)
        int cache) {

  /** キャッシュのスロットの数の上限（2^26）。この上限なら、キャッシュの Φ の配列の長さ（スロット数 × 席数）が int に収まる。 */
  public static final int MAX_CACHE = 1 << 26;

  public LateSettings {
    if (mode == null || !mode.enumerates()) {
      throw new InvalidSetting("mode", "the late mode enumerates the last hand, got " + mode);
    }
    if (Integer.bitCount(cache) != 1) {
      throw new InvalidSetting("cache", "the late cache needs a power of two slots, got " + cache);
    }
  }
}
