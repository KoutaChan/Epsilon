import { useMemo } from "react";
import { playerName } from "../../language/format";
import { useLanguage } from "../../language/useLanguage";
import { useSetting } from "../../settings/deviceSetting.ts";
import { playerNames } from "../../settings/settings.ts";

export interface PlayerNames {
  /** 対局者の呼び名。名前を隠しているときと名前の無いときは「プレイヤー n」にする。 */
  name(name: string, seat: number): string;
}

/** 再生の画面で対局者を呼ぶ名前。名前を隠しているときは、名札も含めて「プレイヤー n」で呼ぶ。 */
export function usePlayerNames(): PlayerNames {
  const { t } = useLanguage();
  const [names] = useSetting(playerNames);
  return useMemo(
    () => ({
      name: (name, seat) => playerName(names === "hidden" ? "" : name, seat, t),
    }),
    [names, t],
  );
}
