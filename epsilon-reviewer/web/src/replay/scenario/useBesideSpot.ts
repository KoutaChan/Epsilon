import { useLayoutEffect, useState } from "react";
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
 * 入らなければ左に置く。位置が決まるまでは null。
 */
export function useBesideSpot(
  editor: { readonly current: HTMLElement | null },
  spot: Spot,
  floating: boolean,
): Place | null {
  const [place, setPlace] = useState<Place | null>(null);
  // 中身が変わると吹き出しの大きさも変わるので、描くたびに測り直す。
  useLayoutEffect(() => {
    if (!floating) return;
    const {
      offsetWidth: width,
      offsetHeight: height,
      offsetParent,
    } = editor.current!;
    const frame = offsetParent!.getBoundingClientRect();
    const target = offsetParent!
      .querySelector(`[data-scenario-key="${spotKey(spot)}"]`)
      ?.getBoundingClientRect();
    if (!target) return;
    const within = (value: number, size: number, limit: number) =>
      Math.max(MARGIN, Math.min(limit - size - MARGIN, value));
    const x = target.left - frame.left;
    const y = target.top - frame.top;
    const right = x + target.width + GAP;
    const next =
      spot.kind === "hand"
        ? {
            left: within(x + (target.width - width) / 2, width, frame.width),
            top: within(y - GAP - height, height, frame.height),
          }
        : {
            left:
              right + width <= frame.width - MARGIN
                ? right
                : Math.max(MARGIN, x - GAP - width),
            top: within(y + (target.height - height) / 2, height, frame.height),
          };
    if (place?.left !== next.left || place.top !== next.top) setPlace(next);
  });
  return place;
}
