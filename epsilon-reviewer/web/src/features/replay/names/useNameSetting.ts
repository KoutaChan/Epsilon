import { useCallback, useMemo, useState } from "react";
import { storedSetting } from "../../../device/storedSetting.ts";

const setting = storedSetting("epsilon-reviewer.playerNames");
const HIDDEN = "hidden";

export interface NameSetting {
  /** 対局者の名前を隠すか。 */
  readonly hidden: boolean;
  /** 名前を隠すかを切り替え、この端末に残す。 */
  setHidden(hidden: boolean): void;
}

/** 対局者の名前を隠すかの設定。この端末に残した設定から始め、残していなければ名前を出す。 */
export function useNameSetting(): NameSetting {
  const [hidden, setHiddenState] = useState(() => setting.read() === HIDDEN);
  const setHidden = useCallback((next: boolean) => {
    setHiddenState(next);
    setting.write(next ? HIDDEN : null);
  }, []);
  return useMemo(() => ({ hidden, setHidden }), [hidden, setHidden]);
}
