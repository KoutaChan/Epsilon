import { useCallback, useMemo, useState } from "react";

const STORAGE_KEY = "epsilon-reviewer.playerNames";
const HIDDEN = "hidden";

function hiddenBefore(): boolean {
  try {
    return localStorage.getItem(STORAGE_KEY) === HIDDEN;
  } catch {
    // ストレージを使えないウィンドウ（プライベートウィンドウなど）では、名前を出して始める。
    return false;
  }
}

export interface NameSetting {
  /** 対局者の名前を隠すか。 */
  readonly hidden: boolean;
  /** 名前を隠すかを切り替え、この端末に残す。 */
  setHidden(hidden: boolean): void;
}

/** 対局者の名前を隠すかの設定。この端末に残した設定から始める。 */
export function useNameSetting(): NameSetting {
  const [hidden, setHiddenState] = useState(hiddenBefore);
  const setHidden = useCallback((next: boolean) => {
    setHiddenState(next);
    try {
      if (next) localStorage.setItem(STORAGE_KEY, HIDDEN);
      else localStorage.removeItem(STORAGE_KEY);
    } catch {
      // 保存できなくても、今の画面では切り替える。
    }
  }, []);
  return useMemo(() => ({ hidden, setHidden }), [hidden, setHidden]);
}
