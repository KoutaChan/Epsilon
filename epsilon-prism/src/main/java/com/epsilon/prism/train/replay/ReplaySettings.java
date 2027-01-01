package com.epsilon.prism.train.replay;

import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Range;

/** 集めた比較を貯めて、くり返し学ぶ時の決まり。 */
public record ReplaySettings(
    @Key(doc = "最初の更新を始めるまでに集める比較の数", value = "15000") @Range(min = 1) int first,
    @Key(doc = "収集側が 1 度に書き出す比較の数", value = "3000") @Range(min = 1, max = 1 << 16) int cohort,
    @Key(doc = "1 本のネットワークが 1 つの比較を読む回数の上限", value = "2") @Range(min = 1, max = 100) int uses,
    @Key(doc = "同じ比較を読み直すまでに挟む行数の下限", value = "1000000") @Range(min = 1) long spacing,
    @Key(doc = "挟む行数を、それまでに読んだ行数のこの割合まで広げる", value = "0.15")
        @Range(min = 0, max = 1, maxInclusive = false)
        double stretch,
    @Key(doc = "k 本目（0 から数える）は、挟む行数をこの割合の k 倍だけ長くする", value = "0.3") @Range(min = 0) double stagger,
    @Key(doc = "比較を置くディスクの目安（GB）。超えると、古い比較から捨てる", value = "100") @Range(min = 1, max = 1e6)
        double room,
    @Key(doc = "手持ちだけで進められる行数がこれを超えている間、更新も受け持つ GPU の収集を休ませる", value = "40000") @Range(min = 1)
        int backlog) {

  /** {@link #room} のバイト数。 */
  public long bytes() {
    return (long) (room * 1e9);
  }
}
