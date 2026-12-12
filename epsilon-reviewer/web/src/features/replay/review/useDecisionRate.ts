import { useMemo } from "react";
import { useLanguage } from "../../../language/LanguageProvider";
import type { PlayerDecisionSummary } from "../model/decisionStats.ts";

/**
 * 判断の数に対する件数の割合を、今の言語の小数 1 桁の百分率の文字にする関数を返す。判断が 1 つも無い席では、値が
 * 無いことを表す文字にする。
 */
export function useDecisionRate(): (
  stats: PlayerDecisionSummary,
  count: number,
) => string {
  const { t, locale } = useLanguage();
  return useMemo(() => {
    const percent = new Intl.NumberFormat(locale, {
      style: "percent",
      minimumFractionDigits: 1,
      maximumFractionDigits: 1,
    });
    return (stats, count) =>
      stats.reviewed === 0
        ? t("replay.noValue")
        : percent.format(count / stats.reviewed);
  }, [t, locale]);
}
