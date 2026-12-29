import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type MouseEvent,
  type MouseEventHandler,
} from "react";
import { useDismiss } from "../../../components/useDismiss.ts";
import type { TableElements } from "../table/tableElements.ts";
import type { Playback } from "./usePlayback.ts";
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
 * 操作バーのメニューの開閉。同時に開くのは 1 つまで。操作バーの外を押したときと、操作バーを隠す結果の画面（解析の
 * 欄の無い形）に移ったときに閉じる。キーとホイールでの再生の操作もここで受け、メニューを開いている間は Esc で閉じる
 * だけにする。
 */
export function usePlaybackMenu(
  elements: TableElements,
  playback: Playback,
): PlaybackMenu {
  const { stage, controlsOnResults, dispatch } = playback;
  const [open, setOpen] = useState<Menu | null>(null);
  const opener = useRef<HTMLElement | null>(null);
  const close = useCallback(() => {
    if (open) opener.current?.focus();
    setOpen(null);
  }, [open]);
  const dismiss = useCallback(() => setOpen(null), []);
  usePlaybackInput({
    surface: elements.root,
    playback,
    menuOpen: open !== null,
    closeMenu: close,
  });
  const insideBar = useCallback(
    (node: Element) => Boolean(elements.playback.current?.contains(node)),
    [elements],
  );
  useDismiss(open !== null, insideBar, dismiss);
  useEffect(() => {
    if (stage !== "table" && !controlsOnResults) setOpen(null);
  }, [stage, controlsOnResults]);
  const toggle = (target: Menu) => (event: MouseEvent<HTMLElement>) => {
    event.preventDefault();
    dispatch({ type: "pause" });
    opener.current = event.currentTarget;
    setOpen(open === target ? null : target);
  };
  return { open, toggle, close, dismiss };
}
