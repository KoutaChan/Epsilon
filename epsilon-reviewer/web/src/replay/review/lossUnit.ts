import { useCallback, useSyncExternalStore } from "react";
import { storedSetting } from "../../settings/storedSetting.ts";
import { lossUnitOf, type LossUnit } from "../document/lossFormat.ts";

const setting = storedSetting("epsilon-reviewer.lossUnit");
const listeners = new Set<() => void>();
let current: LossUnit | null = null;

/** 今の出し方。始めは端末に残した出し方で、残していなければ既定の出し方。 */
function read(): LossUnit {
  current ??= lossUnitOf(setting.read());
  return current;
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** 損失の出し方と、それを変える関数。変えた出し方はこの端末に残し、開いている画面のどこからでも同じ値を読む。 */
export function useLossUnit(): readonly [LossUnit, (unit: LossUnit) => void] {
  const unit = useSyncExternalStore(subscribe, read, read);
  const setUnit = useCallback((next: LossUnit) => {
    current = next;
    setting.write(next);
    for (const listener of listeners) listener();
  }, []);
  return [unit, setUnit] as const;
}
