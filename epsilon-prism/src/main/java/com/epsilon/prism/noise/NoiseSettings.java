package com.epsilon.prism.noise;

import com.epsilon.agent.settings.Change;
import com.epsilon.agent.settings.InvalidSetting;
import com.epsilon.agent.settings.Key;
import java.util.Objects;

/**
 * ラベルのノイズを減らす方法のセクション。
 *
 * <p>TEMPO で {@link NoiseGain#LEDGER_R2} を使うときは、帳簿のモードを APPLY にする。裏ドラは実際の値で学ぶ（期待値で学ぶ指定は受け付けない）。
 *
 * @param crn 共通乱数
 * @param ledger 運の精算の帳簿
 * @param tempo TEMPO
 * @param rates 判断のクラスごとのラベル行の率
 * @param ura 立直の和了で終わった局の、局末の値の作り方（裏ドラの扱い）
 */
public record NoiseSettings(
    @Key(doc = "共通乱数") CrnSettings crn,
    @Key(doc = "運の精算の帳簿のモード", value = "APPLY") LedgerSettings ledger,
    @Key(doc = "TEMPO を使うか", value = "true", change = Change.FIT) TempoSettings tempo,
    @Key(doc = "判断のクラスごとのラベル行の率") RateSettings rates,
    @Key(doc = "立直の和了で終わった局の、局末の値の作り方", value = "REALIZED") UraSettings ura) {

  public NoiseSettings {
    Objects.requireNonNull(crn, "crn");
    Objects.requireNonNull(ledger, "ledger");
    Objects.requireNonNull(tempo, "tempo");
    Objects.requireNonNull(rates, "rates");
    Objects.requireNonNull(ura, "ura");
    if (tempo instanceof TempoSettings.On on
        && on.noiseGain() == NoiseGain.LEDGER_R2
        && !ledger.corrects()) {
      throw new InvalidSetting(
          "tempo.noiseGain",
          "noiseGain LEDGER_R2 raises K′ by the R² of a correction, so it needs ledger mode APPLY");
    }
    if (ura instanceof UraSettings.Expected) {
      throw new InvalidSetting("ura", "the expected ura dora is not available in this jar");
    }
  }
}
