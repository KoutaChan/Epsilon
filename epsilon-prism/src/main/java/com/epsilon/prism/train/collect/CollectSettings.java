package com.epsilon.prism.train.collect;

import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Range;
import java.util.List;

/**
 * 自己対戦と、打ち比べる局面の選び方。
 *
 * <p>本筋は、実際に打ち進める半荘。枝は、本筋の局面で別の手を選んだ時に、局の終わりまで打つ続き。温度と価値の差は、効用の単位で書く。
 */
public record CollectSettings(
    @Key(doc = "対局を進めるスレッド数", value = "12") @Range(min = 1, max = 64) int workers,
    @Key(doc = "1 つのスレッドが同時に進める、本筋と枝の数の合計", value = "768") @Range(min = 1, max = 1024) int tables,
    @Key(doc = "1 つのスレッドが同時に進める半荘の数の上限", value = "320") @Range(min = 1) int games,
    @Key(doc = "収集だけをする GPU で、推論を重ねる数", value = "4") @Range(min = 1, max = 4) int streams,
    @Key(doc = "更新も受け持つ GPU で、推論を重ねる数", value = "2") @Range(min = 1, max = 4) int sharedStreams,
    @Key(doc = "自分の手番で手を選ぶ温度", value = "0.0002") @Range(min = 0, minInclusive = false)
        double temperature,
    @Key(doc = "鳴きと見送りを選ぶ温度", value = "0.0003") @Range(min = 0, minInclusive = false)
        double responseTemperature,
    @Key(doc = "価値に関わらず一様に手を選ぶ確率", value = "0.0001") @Range(min = 0, max = 1, maxInclusive = false)
        double uniform,
    @Key(doc = "枝で、誰も立直していない間、本筋の同じ手順の手を選んでよい価値の差の上限。0 なら合わせない", value = "0.005")
        @Range(min = 0, max = 1)
        double follow,
    @Key(
            doc =
                "方策の番号ごとの、向聴数と受け入れから決める打ち方を価値に足す倍率。番号 0 は全ての局面で、1"
                    + " からは打牌だけを選ぶ局面と北を抜ける局面で足す。最後の値を使い続ける",
            value =
                "[0.18, 0.18, 0.18, 0.144, 0.108, 0.09, 0.072, 0.054, 0.045, 0.036, 0.036, 0.036,"
                    + " 0.036, 0.027, 0.027, 0.027, 0.027, 0.018, 0.018, 0.018, 0.018, 0.0144,"
                    + " 0.0108, 0.0072, 0.0036, 0.0]")
        List<@Range(min = 0, max = 1) Double> prior,
    @Key(doc = "局面の種類ごとの割合で選ぶ、打ち比べ") SamplingSettings sampling,
    @Key(doc = "打ち比べる値打ちの見積もりで選ぶ、打ち比べ") WorthSettings worth) {

  public CollectSettings {
    if (games > tables) {
      throw new IllegalArgumentException("games must not exceed tables: " + games);
    }
    if (prior.isEmpty()) throw new IllegalArgumentException("prior must list at least one scale");
  }

  /** 番号 version の方策で打つ時の {@link #prior} の倍率。 */
  public double prior(int version) {
    return prior.get(Math.min(version, prior.size() - 1));
  }
}
