import { useCallback, useSyncExternalStore } from "react";
import { storedSetting } from "./storedSetting.ts";

/**
 * PC の画面の卓の見せ方。Sidebar は卓の右の欄に AI の候補、解析の指標、再生の操作を並べ、Modern は卓を画面
 * いっぱいに映して AI の候補を卓に重ねる。
 */
export type TableStyle = "sidebar" | "modern";

export const TABLE_STYLES: readonly TableStyle[] = ["sidebar", "modern"];

const DEFAULT_STYLE: TableStyle = "sidebar";
const setting = storedSetting("epsilon-reviewer.tableStyle");
const listeners = new Set<() => void>();
let current: TableStyle | null = null;

/** 今の見せ方。始めは端末に残した見せ方で、残していなければ既定の見せ方。 */
function read(): TableStyle {
  if (current === null) {
    const stored = setting.read();
    current = TABLE_STYLES.find((style) => style === stored) ?? DEFAULT_STYLE;
  }
  return current;
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** 卓の見せ方と、それを変える関数。変えた見せ方はこの端末に残し、開いている画面のどこからでも同じ値を読む。 */
export function useTableStyle(): readonly [
  TableStyle,
  (style: TableStyle) => void,
] {
  const style = useSyncExternalStore(subscribe, read, read);
  const setStyle = useCallback((next: TableStyle) => {
    current = next;
    setting.write(next);
    for (const listener of listeners) listener();
  }, []);
  return [style, setStyle] as const;
}
