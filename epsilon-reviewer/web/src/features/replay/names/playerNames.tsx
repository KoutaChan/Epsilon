import { createContext, useContext, useMemo, type ReactNode } from "react";
import { playerName } from "../../../language/format";
import { useLanguage } from "../../../language/LanguageProvider";
import { useNameSetting, type NameSetting } from "./useNameSetting.ts";

const NameSettingContext = createContext<NameSetting>({
  hidden: false,
  setHidden() {},
});

/** 対局者の名前を隠すかの設定を持ち、内側の再生の画面に渡す。 */
export function PlayerNamesProvider({ children }: { children: ReactNode }) {
  const value = useNameSetting();
  return (
    <NameSettingContext.Provider value={value}>
      {children}
    </NameSettingContext.Provider>
  );
}

export interface PlayerNames extends NameSetting {
  /** 対局者の呼び名。名前を隠しているときと名前の無いときは「プレイヤー n」にする。 */
  name(name: string, seat: number): string;
}

/** 再生の画面で対局者を呼ぶ名前。名前を隠しているときは、名札も含めて「プレイヤー n」で呼ぶ。 */
export function usePlayerNames(): PlayerNames {
  const { t } = useLanguage();
  const { hidden, setHidden } = useContext(NameSettingContext);
  return useMemo(
    () => ({
      hidden,
      setHidden,
      name: (name: string, seat: number) =>
        playerName(hidden ? "" : name, seat, t),
    }),
    [hidden, setHidden, t],
  );
}
