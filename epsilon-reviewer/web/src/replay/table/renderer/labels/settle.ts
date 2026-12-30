import { meets, overlap, type ScreenRect } from "../camera/view.ts";
import type { TagTrack } from "./tracks.ts";

/** 名札を置ける所。 */
export interface TagRoom {
  /** 名札を入れる画面の範囲。 */
  readonly inside: ScreenRect;
  /** 名札が避ける物と、それとの間に空ける長さ。 */
  readonly blocked: readonly ScreenRect[];
  readonly clearance: number;
}

/**
 * 名札を置く所を選ぶ。決まった所から、ずらしの小さい順に右・左の交互に試し、空いている所にする。空いている所が
 * 無ければ、ほかの物と画面の外に重なる面積がいちばん小さい所にする。
 *
 * @param whole 名札の矩形から、「リーチ」の文字が出る所を合わせた矩形を返す
 * @param step ずらす 1 歩（px）
 * @param limit ずらす長さの上限（px）
 */
export function settle(
  track: TagTrack,
  whole: (tag: ScreenRect) => ScreenRect,
  { inside, blocked, clearance }: TagRoom,
  step: number,
  limit: number,
): { readonly spot: ScreenRect; readonly clear: boolean } {
  const fits = ({ x, y, w, h }: ScreenRect) =>
    x >= inside.x &&
    y >= inside.y &&
    x + w <= inside.x + inside.w &&
    y + h <= inside.y + inside.h;
  const covered = (rect: ScreenRect) =>
    blocked.reduce(
      (sum, other) => sum + overlap(rect, other),
      fits(rect) ? 0 : rect.w * rect.h - overlap(rect, inside),
    );
  let best = track(0),
    least = Infinity;
  for (let i = 0; Math.ceil(i / 2) * step <= limit; i++) {
    const spot = track(Math.ceil(i / 2) * (i % 2 === 0 ? -step : step)),
      rect = whole(spot);
    if (fits(rect) && !blocked.some((other) => meets(rect, other, clearance)))
      return { spot, clear: true };
    const area = covered(rect);
    if (area < least) {
      best = spot;
      least = area;
    }
  }
  return { spot: best, clear: false };
}
