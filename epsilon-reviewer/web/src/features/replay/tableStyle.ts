import { useCallback, useSyncExternalStore } from "react";

/**
 * PC の画面の卓の見せ方。Sidebar は卓の右の欄に AI の候補と直近の行動を並べ、Modern は卓を画面いっぱいに映して
 * AI の候補を卓の左に重ねる。
 */
export type TableStyle = "sidebar" | "modern";

export const TABLE_STYLES: readonly TableStyle[] = ["sidebar", "modern"];

const STORAGE_KEY = "epsilon-reviewer.tableStyle";
const listeners = new Set<() => void>();
let current: TableStyle | null = null;

function stored(): TableStyle {
  try {
    const value = localStorage.getItem(STORAGE_KEY);
    if (value === "sidebar" || value === "modern") return value;
  } catch {
    // ストレージを使えないウィンドウ（プライベートウィンドウなど）では、既定の見せ方で始める。
  }
  return "sidebar";
}

function read(): TableStyle {
  return (current ??= stored());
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
    try {
      localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // 保存できなくても、今の画面では切り替える。
    }
    for (const listener of listeners) listener();
  }, []);
  return [style, setStyle] as const;
}
