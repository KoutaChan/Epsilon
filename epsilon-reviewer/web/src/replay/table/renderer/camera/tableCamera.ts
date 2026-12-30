import type { Box3 } from "three";
import {
  OPPONENT_SLOTS,
  RIVER_ROW_TILES,
  RIVER_ROWS,
  type OpponentDimensions,
  type TableDimensions,
} from "../geometry/dimensions.ts";
import {
  FELT,
  TILE_BASE_Z,
  TILE_DEPTH,
  TILE_HEIGHT,
} from "../geometry/metrics.ts";
import { seatBox } from "../geometry/seats.ts";
import { onPlane, toScreen, type View } from "./view.ts";

// 卓を映すカメラ。卓の中心の少し手前を見下ろす。

/** 見る点の、卓の中心からの y。 */
const TARGET_Y = -1;
/** 他家の列の外に空ける卓面の幅（牌の縦の長さが 1）。 */
const FELT_BEYOND_ROWS = 2;

/** 卓のカメラを、見る点から distance 離し、仰角 elevation（ラジアン）で見下ろさせる。 */
export function aimTable(
  { camera }: View,
  elevation: number,
  distance: number,
): void {
  camera.position.set(
    0,
    TARGET_Y - Math.cos(elevation) * distance,
    Math.sin(elevation) * distance,
  );
  camera.lookAt(0, TARGET_Y, 0);
  camera.updateMatrixWorld();
  camera.updateProjectionMatrix();
}

/**
 * 画面に収める卓の箱。自家の河と、他家の列を置ける範囲。
 *
 * @param lift 他家の列の箱に足す、届く途中のツモ牌を持ち上げる高さ
 */
export function tableBoxes(
  { river, opponents }: TableDimensions,
  lift: number,
): Box3[] {
  const left = river.start - river.tile / 2,
    depth = (TILE_HEIGHT / 2) * opponents.tile;
  return [
    seatBox(
      "south",
      [left, left + (RIVER_ROW_TILES - 1) * river.pitchX + river.tile],
      [
        -river.outer,
        -river.outer +
          (RIVER_ROWS - 1) * river.pitchY +
          TILE_HEIGHT * river.tile,
      ],
      [TILE_BASE_Z, TILE_BASE_Z + TILE_DEPTH],
    ),
    ...OPPONENT_SLOTS.map((slot) =>
      seatBox(
        slot,
        [opponents.slots[slot].left, opponents.slots[slot].right],
        [-opponents.radius - depth, -opponents.radius + depth],
        [TILE_BASE_Z, TILE_BASE_Z + TILE_HEIGHT * opponents.tile + lift],
      ),
    ),
  ];
}

/** 対面の牌 1 枚が画面に映る幅。 */
export function oppositeTileWidth(
  view: View,
  { tile, radius }: OpponentDimensions,
): number {
  const end = (x: number) =>
    toScreen(view, x, radius, TILE_BASE_Z + (TILE_HEIGHT / 2) * tile).x;
  return end(tile / 2) - end(-tile / 2);
}

/** 卓の中心から左右に x、手前に y 離れた点が、角の丸い正方形の卓面の中に入る、いちばん小さい卓の倍率。 */
function expansionTo(x: number, y: number): number {
  const half = FELT.size / 2,
    // 卓の中心から、角の丸みの円の中心までの距離。
    inner = half - FELT.corner,
    far = Math.max(x, y),
    near = Math.min(x, y),
    straight = far / half;
  if (near <= inner * straight) return straight;
  // 点が角の丸みの円の上に来る倍率 e。(far - inner·e)² + (near - inner·e)² = (FELT.corner·e)² を解く。
  const a = 2 * inner ** 2 - FELT.corner ** 2,
    b = inner * (far + near);
  return (b - Math.sqrt(b ** 2 - a * (far ** 2 + near ** 2))) / a;
}

/**
 * 卓を広げる倍率。他家の列の外に、どの辺も同じだけ卓面を空ける。
 *
 * @param fill 画面の下の左右の角に映る所まで、卓面を届かせるか
 */
export function tableExpansion(
  view: View,
  { tile, radius }: OpponentDimensions,
  fill: boolean,
): number {
  const around =
    (radius + (1 / 2 + FELT_BEYOND_ROWS) * TILE_HEIGHT * tile) /
    (FELT.size / 2);
  if (!fill) return around;
  const corners = [0, view.width].map((x) =>
    onPlane(view, { x, y: view.height }, 0),
  );
  return Math.max(
    around,
    expansionTo(
      Math.max(...corners.map(({ x }) => Math.abs(x))),
      Math.max(0, ...corners.map(({ y }) => -y)),
    ),
  );
}
