import { useEffect, useRef, useState } from "react";

/** 続けて 1 つずつ行う操作の状態。 */
export interface Task {
  readonly busy: boolean;
  /** 最後の操作の失敗。無ければ null。 */
  readonly error: unknown;
  clearError(): void;
  /** 操作を始める。前の操作が済んでいなければ、その結果も失敗も捨てる。部品を外した後の結果も捨てる。 */
  run<T>(operation: () => Promise<T>, complete?: (value: T) => void): void;
}

export function useTask(): Task {
  const latest = useRef<object | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  useEffect(
    () => () => {
      latest.current = null;
    },
    [],
  );
  const run = <T>(
    operation: () => Promise<T>,
    complete?: (value: T) => void,
  ) => {
    const ticket = (latest.current = {});
    const settle = (finish: () => void) => {
      if (latest.current !== ticket) return;
      setBusy(false);
      finish();
    };
    setBusy(true);
    setError(null);
    operation().then(
      (value) => settle(() => complete?.(value)),
      (cause: unknown) => settle(() => setError(cause)),
    );
  };
  return { busy, error, clearError: () => setError(null), run };
}
