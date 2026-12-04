package com.epsilon.prism.settings;

import com.epsilon.agent.settings.Case;
import com.epsilon.agent.settings.Choice;
import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Range;
import com.epsilon.prism.noise.TempoLrMode;
import java.util.Objects;

/**
 * まとめ直しのセクション。まとめ直しは、反復の境目で、残してある直近のコホートを古い順に 1 つずつ、TEMPO の 1 反復と同じ教師でもう一度
 * 学ぶ。違うのは学習率の倍率だけで、最後のコホートは学習率の下限を TEMPO の倍率まで下げて終える。まとめ直したネットワークは、次の反復の
 * 生徒の始めのネットワークとアンカーになる。打つネットワークの作り方は変えない。
 */
@Choice(key = "enabled", doc = "まとめ直しを使うか")
public sealed interface ConsolidateSettings {

  /**
   * バージョン {@code version} の学習中のネットワークをまとめ直すか（そのバージョンから始める反復の前に行う）。
   *
   * @param version 閉じた反復の数 + 1
   */
  boolean due(int version);

  /** まとめ直さない。 */
  @Case("false")
  record Off() implements ConsolidateSettings {

    @Override
    public boolean due(int version) {
      return false;
    }
  }

  /**
   * まとめ直す。閉じた反復の数が {@code period} の倍数で、{@code window} 以上になった境目で行う。
   *
   * @param period まとめ直しの周期（反復）
   * @param window たどり直すコホートの数
   * @param lrMode たどり直すときの学習率の倍率の決め方
   * @param lrScale その倍率にさらに掛ける倍率（0 より大きく 1 以下）
   */
  @Case("true")
  record On(
      @Key(doc = "まとめ直しの周期（閉じた反復の数がこの倍数になった境目で行う）", value = "16") @Range(min = 1) int period,
      @Key(doc = "たどり直すコホートの数（直近から数える。fit.keepCohorts 以下）", value = "16") @Range(min = 1)
          int window,
      @Key(doc = "たどり直すときの学習率の倍率（FULL は 1 倍、GAIN はそのコホートを学んだ反復と同じ倍率）", value = "FULL")
          TempoLrMode lrMode,
      @Key(doc = "たどり直すときの学習率に、lrMode の倍率の上からさらに掛ける倍率", value = "1.0")
          @Range(min = 0, minInclusive = false, max = 1)
          double lrScale)
      implements ConsolidateSettings {

    public On {
      Objects.requireNonNull(lrMode, "lrMode");
    }

    @Override
    public boolean due(int version) {
      int closed = version - 1;
      return closed >= window && closed % period == 0;
    }

    /**
     * たどり直すコホートの学習率のピークに掛ける倍率を返す。{@code lrMode} の倍率に {@code lrScale} を掛けた値。
     *
     * @param tempo そのコホートを学んだ反復の学習率の倍率
     */
    public double peakScale(double tempo) {
      return lrScale
          * switch (lrMode) {
            case FULL -> 1;
            case GAIN -> tempo;
          };
    }
  }
}
