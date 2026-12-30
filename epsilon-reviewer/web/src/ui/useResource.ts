import { useCallback, useEffect, useState } from "react";

type ResourceState<T> =
  | { readonly status: "loading" }
  | { readonly status: "error"; readonly error: unknown }
  | { readonly status: "ready"; readonly value: T };

/** 読み込む値と、その状態。 */
export type Resource<T> = ResourceState<T> & {
  /** もう一度読み込む。いつも同じ関数。 */
  readonly reload: () => void;
};

/**
 * 部品を載せたとき、deps の値が変わったとき、reload を呼んだときに読み込む。前の読み込みは中止し、その結果は
 * 使わない。load は deps の値だけを使うこと。
 */
export function useResource<T>(
  load: (signal: AbortSignal) => Promise<T>,
  deps: readonly unknown[],
): Resource<T> {
  const [state, setState] = useState<ResourceState<T>>({ status: "loading" });
  const [attempt, setAttempt] = useState(0);
  const reload = useCallback(() => setAttempt((value) => value + 1), []);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    const settle = (next: ResourceState<T>) => {
      if (!signal.aborted) setState(next);
    };
    setState((current) =>
      current.status === "loading" ? current : { status: "loading" },
    );
    load(signal).then(
      (value) => settle({ status: "ready", value }),
      (error: unknown) => settle({ status: "error", error }),
    );
    return () => controller.abort();
  }, [attempt, ...deps]);
  return { ...state, reload };
}
