import type { Box3 } from "three";
import {
  OPPONENT_SLOTS,
  type OpponentDimensions,
  type OpponentSlot,
  type RowSlot,
} from "../geometry/dimensions.ts";
import {
  DRAW_LIFT,
  TILE_BASE_Z,
  TILE_DEPTH,
  TILE_HEIGHT,
} from "../geometry/metrics.ts";
import {
  ADDED_KAN_REACH,
  PLAYER_ROW_CENTER,
  rowWidth,
} from "../geometry/rows.ts";
import { seatBox, seatPoint, type Span } from "../geometry/seats.ts";
import {
  meets,
  screenRect,
  toScreen,
  type ScreenRect,
  type View,
} from "./view.ts";

// 他家の列が画面に映る所。列は、席から見た x の範囲で指す。

/**
 * 列に置く牌の箱。outer・inner は列の真ん中の線から卓のふちの側・卓の真ん中の側への長さ、tall は高さで、牌の幅を 1
 * とする。lift は牌を持ち上げる高さ（卓の上の長さ）。
 */
export interface TileBox {
  readonly outer: number;
  readonly inner: number;
  readonly tall: number;
  readonly lift: number;
}
/** 立てた手牌とツモ牌。 */
export const STANDING_TILE: TileBox = {
  outer: TILE_DEPTH / 2,
  inner: TILE_DEPTH / 2,
  tall: TILE_HEIGHT,
  lift: 0,
};
/** 表に寝かせた副露の牌。 */
export const LYING_TILE: TileBox = {
  outer: TILE_HEIGHT / 2,
  inner: TILE_HEIGHT / 2,
  tall: TILE_DEPTH,
  lift: 0,
};
/** 列のどの牌も入る箱（表に寝かせた牌、加槓で足した牌、立てた牌）。 */
const ANY_TILE: TileBox = {
  outer: TILE_HEIGHT / 2,
  inner: ADDED_KAN_REACH,
  tall: TILE_HEIGHT,
  lift: 0,
};
/** 届く途中のツモ牌を持ち上げる高さも入れた、ANY_TILE の箱。 */
const MOVING_TILE: TileBox = { ...ANY_TILE, lift: DRAW_LIFT };

/** 列の x の範囲にある牌を入れる箱。 */
export function rowBox(
  slot: OpponentSlot,
  { radius, tile }: OpponentDimensions,
  x: Span,
  { outer, inner, tall, lift }: TileBox,
): Box3 {
  return seatBox(
    slot,
    x,
    [-radius - outer * tile, -radius + inner * tile],
    [TILE_BASE_Z, TILE_BASE_Z + tall * tile + lift],
  );
}

/** 牌を入れない画面の矩形と、牌との間に空ける長さ。 */
export interface KeepOut {
  readonly rect: ScreenRect;
  readonly gap: number;
}

/** 副露の無い列を、席の真ん中に置いたときの両端。 */
function centeredRow({ tile }: OpponentDimensions): RowSlot {
  const half = rowWidth([]) / 2;
  return {
    left: (PLAYER_ROW_CENTER - half) * tile,
    right: (PLAYER_ROW_CENTER + half) * tile,
  };
}

/**
 * 真ん中に置いた列の端の牌が、矩形に入るか。手牌の始まる端には立てた手牌だけが来る。反対の端には副露の牌も来る
 * （副露 4 つの列は、副露の無い列と同じほどの長さ）。
 */
export function rowsMeet(
  view: View,
  opponents: OpponentDimensions,
  { rect, gap }: KeepOut,
): boolean {
  const { tile } = opponents,
    { left, right } = centeredRow(opponents);
  return OPPONENT_SLOTS.some((slot) =>
    [
      rowBox(slot, opponents, [left, left + tile], STANDING_TILE),
      rowBox(slot, opponents, [right - tile, right], ANY_TILE),
    ].some((box) => meets(screenRect(view, box), rect, gap)),
  );
}

/**
 * 列を置ける範囲から、矩形に入る端を削る。端の牌 1 枚が矩形から離れるまで、牌の幅の 1/4 ずつ、副露の無い列を真ん中に
 * 置く所の手前まで削る。
 */
export function clipSlots(
  view: View,
  opponents: OpponentDimensions,
  { rect, gap }: KeepOut,
): OpponentDimensions["slots"] {
  const { tile } = opponents,
    step = tile / 4,
    centered = centeredRow(opponents);
  const clip = (slot: OpponentSlot): RowSlot => {
    const covered = (left: number, right: number) =>
      meets(
        screenRect(view, rowBox(slot, opponents, [left, right], MOVING_TILE)),
        rect,
        gap,
      );
    let { left, right } = opponents.slots[slot];
    while (left + step <= centered.left && covered(left, left + tile))
      left += step;
    while (right - step >= centered.right && covered(right - tile, right))
      right -= step;
    return { left, right };
  };
  return { west: clip("west"), north: clip("north"), east: clip("east") };
}

/** 上家か下家の列の真ん中の 3 枚が画面に映る範囲。名札とその上の「リーチ」の文字は、この高さに入る。 */
export function rowMiddle(
  view: View,
  slot: "west" | "east",
  opponents: OpponentDimensions,
): ScreenRect {
  const { tile } = opponents,
    center = PLAYER_ROW_CENTER * tile;
  return screenRect(
    view,
    rowBox(
      slot,
      opponents,
      [center - 1.5 * tile, center + 1.5 * tile],
      ANY_TILE,
    ),
  );
}

/** 上家か下家の列の真ん中の線を延ばして、画面の高さ y に来る所の x。 */
export function rowLineAt(
  view: View,
  slot: "west" | "east",
  { slots, radius }: OpponentDimensions,
  y: number,
): number {
  const end = (rowX: number) => {
    const { x, y } = seatPoint(slot, rowX, -radius);
    return toScreen(view, x, y, TILE_BASE_Z);
  };
  const a = end(slots[slot].left),
    b = end(slots[slot].right);
  return a.x + ((b.x - a.x) * (y - a.y)) / (b.y - a.y);
}
