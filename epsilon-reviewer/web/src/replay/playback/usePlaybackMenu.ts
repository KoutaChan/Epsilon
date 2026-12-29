import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type MouseEvent,
  type MouseEventHandler,
} from "react";
import { useDismiss } from "../../ui/useDismiss.ts";
import { useReplay } from "../ReplayContext.ts";
import { usePlaybackInput } from "./usePlaybackInput.ts";

/** 操作バーのメニュー。局、視点、設定。 */
export type Menu = "round" | "seat" | "options";

export interface PlaybackMenu {
  /** 開いているメニュー。どれも開いていなければ null。 */
  readonly open: Menu | null;
  /** メニューを開くボタンのクリックで呼ぶ関数を返す。再生を止めてそのメニューを開き、開いていれば閉じる。 */
  toggle(target: Menu): MouseEventHandler<HTMLElement>;
  /** メニューを閉じ、そのメニューを開いたボタンへフォーカスを戻す。 */
  close(): void;
  /** フォーカスを動かさずにメニューを閉じる。 */
  dismiss(): void;
}

/**
 * 操作バーのメニューの開閉。同時に開くのは 1 つまで。操作バーの外を押したときと、操作バーの使えない位置に移ったときに
 * 閉じる。キーとホイールでの再生の操作もここで受け、メニューを開いている間は Esc で閉じるだけにする。
 */
export function usePlaybackMenu(): PlaybackMenu {
  const { playback, elements } = useReplay();
  const { position, controlsOnResults, dispatch } = playback;
  const [open, setOpen] = useState<Menu | null>(null);
  const opener = useRef<HTMLElement | null>(null);
  const close = useCallback(() => {
    opener.current?.focus();
    setOpen(null);
  }, []);
  const dismiss = useCallback(() => setOpen(null), []);
  usePlaybackInput(open !== null, close);
  useDismiss(
    open !== null,
    (target) => elements.playback.current!.contains(target),
    dismiss,
  );
  const usable = position.stage === "table" || controlsOnResults;
  useEffect(() => {
    if (!usable) dismiss();
  }, [usable, dismiss]);
  const toggle = (target: Menu) => (event: MouseEvent<HTMLElement>) => {
    event.preventDefault();
    dispatch({ type: "pause" });
    opener.current = event.currentTarget;
    setOpen(open === target ? null : target);
  };
  return { open, toggle, close, dismiss };
}
