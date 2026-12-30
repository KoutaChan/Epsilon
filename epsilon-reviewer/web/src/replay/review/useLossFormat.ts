import { useMemo } from "react";
import { useLanguage } from "../../language/useLanguage";
import { useSetting } from "../../settings/deviceSetting.ts";
import { lossUnit } from "../../settings/settings.ts";
import { lossFormat } from "../document/loss.ts";
import { useReplay } from "../ReplayContext.ts";

/** 損失を文字にする関数を返す。単位は、設定に従って、モデルが学んだ報酬の単位か、モデルの効用のままにする。 */
export function useLossFormat(): (loss: number) => string {
  const { t, language } = useLanguage();
  const { reward } = useReplay().playback.game.model;
  const [unit] = useSetting(lossUnit);
  return useMemo(
    () => lossFormat(unit === "raw" ? undefined : reward, language, t),
    [unit, reward, language, t],
  );
}
