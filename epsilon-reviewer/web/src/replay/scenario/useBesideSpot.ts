import { useLayoutEffect, useState } from "react";
import type { Screen } from "../layout/screen.ts";
import { spotKey, type Spot } from "./edit.ts";

/** 吹き出しと押した所との間隔（px）。 */
const GAP = 12;
/** 吹き出しと画面の縁との最小の間隔（px）。 */
const MARGIN = 8;

interface Place {
  readonly left: number;
  readonly top: number;
}

/**
 * 吹き出しを、押した所のそばに、画面からはみ出さないように置く所。手牌は横一列に並ぶので上に、ほかは右に置き、右に
 * 入らなければ左に置く。編集すると押した所の形も変わるので、開いたときに 1 度だけ決め、開いている間は動かさない。
 * 位置が決まるまでと、浮かべない縦の画面では null。
 */
export function useBesideSpot(
  editor: { readonly current: HTMLElement | null },
  spot: Spot,
  { layout, frame }: Screen,
): Place | null {
  const [place, setPlace] = useState<Place | null>(null);
  useLayoutEffect(() => {
    if (layout !== "desktop") return;
    const {
      offsetWidth: width,
      offsetHeight: height,
      offsetParent,
    } = editor.current!;
    const origin = offsetParent!.getBoundingClientRect();
    const target = offsetParent!
      .querySelector(`[data-scenario-key="${spotKey(spot)}"]`)!
      .getBoundingClientRect();
    const x = target.left - origin.left;
    const y = target.top - origin.top;
    // 置ける範囲。枠の左上を原点に測った、画面の縁の内側。
    const least = { left: MARGIN - frame.left, top: MARGIN - frame.top };
    const most = {
      left: frame.width + frame.right - width - MARGIN,
      top: frame.height - height - MARGIN,
    };
    const inside = (left: number, top: number): Place => ({
      left: Math.max(least.left, Math.min(most.left, left)),
      top: Math.max(least.top, Math.min(most.top, top)),
    });
    const right = x + target.width + GAP;
    setPlace(
      spot.kind === "hand"
        ? inside(x + (target.width - width) / 2, y - GAP - height)
        : inside(
            right <= most.left ? right : x - GAP - width,
            y + (target.height - height) / 2,
          ),
    );
  }, []);
  return place;
}
