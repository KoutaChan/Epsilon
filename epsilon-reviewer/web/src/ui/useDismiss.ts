import { useLayoutEffect } from "react";

/** 開いているメニューの外を押すか、フォーカスが外へ移るか、Escape を押したときに閉じる。 */
export function useDismiss(
  open: boolean,
  contains: (target: Element) => boolean,
  outside: () => void,
  escape?: () => void,
) {
  // メニューが画面から消える更新の中で外す。残っていると、次の画面へのフォーカスの移動で、もう無い要素を調べる。
  useLayoutEffect(() => {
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
