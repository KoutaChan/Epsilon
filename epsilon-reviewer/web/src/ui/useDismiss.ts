import { useEffect } from "react";

/** 開いているメニューの外を押すか、フォーカスが外へ移るか、Escape を押したときに閉じる。 */
export function useDismiss(
  open: boolean,
  contains: (target: Element) => boolean,
  outside: () => void,
  escape?: () => void,
) {
  useEffect(() => {
    if (!open) return;
    const leave = ({ target }: Event) => {
      if (!(target instanceof Element) || !contains(target)) outside();
    };
    const keyboard = (event: KeyboardEvent) => {
      if (event.key === "Escape") escape?.();
    };
    document.addEventListener("pointerdown", leave);
    document.addEventListener("focusin", leave);
    if (escape) document.addEventListener("keydown", keyboard);
    return () => {
      document.removeEventListener("pointerdown", leave);
      document.removeEventListener("focusin", leave);
      if (escape) document.removeEventListener("keydown", keyboard);
    };
  }, [open, contains, outside, escape]);
}
