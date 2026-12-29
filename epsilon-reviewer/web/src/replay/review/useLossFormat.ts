import type { RankReward } from "@epsilon-reviewer/protocol/model";
import { useMemo } from "react";
import { useLanguage } from "../../language/useLanguage";
import { useSetting } from "../../settings/deviceSetting.ts";
import { lossUnit } from "../../settings/settings.ts";
import { lossFormatter } from "../document/lossFormat.ts";

/** 損失を、設定した出し方の、今の言語の文字にする関数を返す（lossFormatter）。 */
export function useLossFormat(
  reward: RankReward | undefined,
): (loss: number) => string {
  const { t, language } = useLanguage();
  const [unit] = useSetting(lossUnit);
  return useMemo(
    () => lossFormatter(reward, language, (key) => t(key), unit),
    [reward, t, language, unit],
  );
}
