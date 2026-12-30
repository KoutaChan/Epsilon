import { useEffect } from "react";
import { useReplay } from "../ReplayContext.ts";

/** これらの要素の中でキーを押したりホイールを回したりしても、再生は動かさない。 */
const INTERACTIVE_TARGETS =
  "input,textarea,select,button,summary,a,dialog,[contenteditable]:not([contenteditable=false]),[role=dialog],[role=menu],.em-review-detail,.em-scenario-panel,.em-scenario-editor,.em-scenario-targets";
/** 縦に送れる欄。この中のホイールは、欄がその向きにまだ送れるときは欄を送り、送れないときは再生を動かす。 */
const SCROLL_BOXES = ".em-outcome-scroll,.em-scenario-warnings > ul";

/** 小さな wheel のイベントが続くとき（タッチパッドや慣性スクロール）は、縦の量がこれだけたまるごとに 1 つ動かす（px）。 */
const WHEEL_STEP_PX = 50;
/** wheel のイベントがこれより長く空いたら新しい操作として数え、次のイベントですぐ 1 つ動かす（ms）。 */
const WHEEL_PAUSE_MS = 150;
/** deltaMode の値のうち、量が px のもの（WheelEvent.DOM_DELTA_PIXEL）。 */
const DELTA_PIXEL = 0;

const boxAround = (target: EventTarget | null, selector: string) =>
  target instanceof Element ? target.closest(selector) : null;

/** 再生の操作として受けるイベントか。修飾キーを押したイベントと、ほかの操作の要素の中のイベントは受けない。 */
const isForPlayback = (event: KeyboardEvent | WheelEvent) =>
  !(
    event.defaultPrevented ||
    event.ctrlKey ||
    event.metaKey ||
    event.altKey ||
    event.shiftKey ||
    boxAround(event.target, INTERACTIVE_TARGETS)
  );

/** 欄が amount の向き（正が下）にまだ送れるか。拡大の端数で残る 1px 未満のずれは、端に着いたと見る。 */
const scrollsToward = (box: Element, amount: number) =>
  amount > 0
    ? box.scrollTop + box.clientHeight < box.scrollHeight - 1
    : box.scrollTop >= 1;

/**
 * 縦のホイールの操作を、1 つずつの位置の移動に数え直して move を呼ぶ。操作の始めのイベントではすぐ動かし、続くイベント
 * と向きを変えた後のイベントでは、縦の量が WHEEL_STEP_PX たまるごとに動かす。欄を送った操作は、欄が端に着いた後の慣性
 * まで欄に任せ、端で新しく始めた操作で再生を動かす。
 */
export function wheelListener(move: (delta: 1 | -1) => void) {
  /** 続いている操作の最後のイベントの時刻と向きと、まだ移動に替えていない縦の量（px）。 */
  let travel = { time: -Infinity, direction: 0, rest: 0 };
  /** 欄を送った最後のイベントの時刻。 */
  let scrolledAt = -Infinity;
  return (event: WheelEvent) => {
    const { deltaX, deltaY, timeStamp: time } = event;
    if (!isForPlayback(event) || Math.abs(deltaX) >= Math.abs(deltaY)) return;
    const box = boxAround(event.target, SCROLL_BOXES);
    if (
      box &&
      (time - scrolledAt <= WHEEL_PAUSE_MS || scrollsToward(box, deltaY))
    ) {
      scrolledAt = time;
      travel = { time: -Infinity, direction: 0, rest: 0 };
      return;
    }
    event.preventDefault();
    const direction = deltaY > 0 ? 1 : -1,
      // 行やページで数えるホイールには刻みがあるので、イベント 1 つを 1 刻みとして扱う。
      amount =
        event.deltaMode === DELTA_PIXEL ? Math.abs(deltaY) : WHEEL_STEP_PX,
      carried =
        time - travel.time > WHEEL_PAUSE_MS
          ? WHEEL_STEP_PX
          : travel.direction === direction
            ? travel.rest
            : 0,
      total = carried + amount;
    travel = { time, direction, rest: total % WHEEL_STEP_PX };
    if (total >= WHEEL_STEP_PX) move(direction);
  };
}

/**
 * ← → で 1 つ戻る・進む。Space で再生と一時停止を切り替える。縦のホイールは 1 刻みで 1 つ動かす。メニューを開いている
 * 間は、Esc で閉じるだけにする。
 */
export function usePlaybackInput(
  menuOpen: boolean,
  closeMenu: () => void,
): void {
  const { playback, elements } = useReplay();
  const { move, togglePlay } = playback;
  useEffect(() => {
    if (menuOpen) {
      const escape = (event: KeyboardEvent) => {
        if (event.key !== "Escape" || event.defaultPrevented) return;
        event.preventDefault();
        closeMenu();
      };
      document.addEventListener("keydown", escape);
      return () => document.removeEventListener("keydown", escape);
    }
    const surface = elements.root.current!;
    const keyboard = (event: KeyboardEvent) => {
      if (!isForPlayback(event)) return;
      const { key, repeat } = event;
      if (key !== "ArrowRight" && key !== "ArrowLeft" && key !== " ") return;
      event.preventDefault();
      if (key !== " ") move(key === "ArrowRight" ? 1 : -1);
      else if (!repeat) togglePlay();
    };
    const wheel = wheelListener(move);
    document.addEventListener("keydown", keyboard);
    surface.addEventListener("wheel", wheel, { passive: false });
    return () => {
      document.removeEventListener("keydown", keyboard);
      surface.removeEventListener("wheel", wheel);
    };
  }, [elements, menuOpen, closeMenu, move, togglePlay]);
}
