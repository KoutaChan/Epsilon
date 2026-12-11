import type { RankReward } from "@epsilon-reviewer/protocol/model";
import { useMemo } from "react";
import { useLanguage } from "../../../language/LanguageProvider";
import { lossFormatter } from "../model/lossFormat.ts";
import { useLossUnit } from "./lossUnit.ts";

/**
 * 損失を、設定した出し方（モデルが学んだ報酬の単位か、従来の値）の、今の言語の文字にする関数を返す
 * （lossFormatter）。
 */
export function useLossFormat(
  reward: RankReward | undefined,
): (loss: number) => string {
  const { t, locale } = useLanguage();
  const [lossUnit] = useLossUnit();
  return useMemo(
    () => lossFormatter(reward, locale, (key) => t(key), lossUnit),
    [reward, t, locale, lossUnit],
  );
}
