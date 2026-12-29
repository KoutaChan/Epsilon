import { useSyncExternalStore } from "react";

/** この端末に残す設定 1 つ。値は決まった選択肢のどれかで、開いている画面のどこからでも同じ値を読む。 */
export interface DeviceSetting<T extends string> {
  /** 今の値。始めは端末に残した値で、残していないときと、残した値が今の選択肢に無いときは既定の値。 */
  read(): T;
  /** 値を変えて端末に残す。ストレージを使えないウィンドウでも、開いている画面の値は変わる。 */
  write(value: T): void;
  /** 値が変わるたびに listener を呼ぶ。返した関数を呼ぶと、呼ぶのをやめる。 */
  subscribe(listener: () => void): () => void;
}

export function deviceSetting<T extends string>(
  name: string,
  values: readonly T[],
  fallback: T,
): DeviceSetting<T> {
  const key = `epsilon-reviewer.${name}`;
  const listeners = new Set<() => void>();
  let current: T | undefined;
  return {
    read() {
      if (current === undefined) {
        const stored = readStorage(key);
        current = values.find((value) => value === stored) ?? fallback;
      }
      return current;
    },
    write(value) {
      current = value;
      writeStorage(key, value);
      for (const listener of listeners) listener();
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
}

/** 設定の今の値と、それを変える関数。 */
export function useSetting<T extends string>(
  setting: DeviceSetting<T>,
): readonly [T, (value: T) => void] {
  const value = useSyncExternalStore(
    setting.subscribe,
    setting.read,
    setting.read,
  );
  return [value, setting.write];
}

// ストレージを使えないウィンドウ（プライベートウィンドウなど）では、localStorage に触るだけで例外が出る。

function readStorage(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeStorage(key: string, value: string): void {
  try {
    localStorage.setItem(key, value);
  } catch {
    // 残せないだけで、開いている画面の設定は変わっている。
  }
}
