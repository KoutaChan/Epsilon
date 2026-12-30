import type { RiverTile } from "@epsilon-reviewer/protocol/result";
import {
  RIVER_ROW_TILES,
  RIVER_ROWS,
  type RiverDimensions,
  type TableDimensions,
} from "./dimensions.ts";
import { TILE_HEIGHT } from "./metrics.ts";
import { ADDED_KAN_REACH } from "./rows.ts";
import type { Span } from "./seats.ts";

/** 席から見た卓の上の点。 */
interface Spot {
  readonly x: number;
  readonly y: number;
}

/** 河に並ぶ牌 1 枚。index は河の中の位置（鳴かれた牌も数える）。 */
export interface PlacedRiverTile extends Spot {
  readonly index: number;
  readonly sideways: boolean;
}

/**
 * 河に並ぶ index 枚目（鳴かれた牌は数えない）の、段と段の中の位置。段は卓の中央の側が 0。13 枚目から後は、何枚に
 * なっても 3 段目に並べる。
 */
export function riverSlot(index: number): {
  readonly row: number;
  readonly column: number;
} {
  const row = Math.min(Math.floor(index / RIVER_ROW_TILES), RIVER_ROWS - 1);
  return { row, column: index - row * RIVER_ROW_TILES };
}

/** 河を並べる。立直の宣言牌は横に曲げ、宣言牌が鳴かれていれば、次に河に残る牌を曲げる。 */
export function placeRiver(
  river: readonly RiverTile[],
  { tile, pitchX, pitchY, start, radius }: RiverDimensions,
): PlacedRiverTile[] {
  const placed: PlacedRiverTile[] = [];
  let declared = false,
    // 横向きの牌が、段の先へ伸ばした長さ。
    widened = 0;
  for (const [index, discarded] of river.entries()) {
    declared ||= discarded.riichi === true;
    if (discarded.called) continue;
    const { row, column } = riverSlot(placed.length),
      extra = declared ? tile * (TILE_HEIGHT - 1) : 0;
    if (column === 0) widened = 0;
    placed.push({
      index,
      x: start + column * pitchX + widened + extra / 2,
      y: -radius - row * pitchY,
      sideways: declared,
    });
    widened += extra;
    declared = false;
  }
  return placed;
}

/** 河を囲む 2 本の線の、河の外の端からの間と、線の間（卓の上の長さ）。 */
export const RIVER_FRAME = { gap: 0.1, width: 0.12 } as const;
/** 河を囲む線の内に置く北と、河の右端の横向きの牌の間（河の牌の幅が 1）。 */
const NUKI_GAP = 0.5;
/** 河を囲む線の外に置く北を、外の線と他家の列の牌から離す距離（卓の上の長さ）。 */
const NUKI_CLEARANCE = 0.12;

/**
 * 抜いた北の index 枚目（0 から）を置く所。河の牌と同じ大きさで、列とは別に卓の上に置く。
 *
 * 河を囲む線と他家の列の間に牌を縦に置ける卓では、1 枚目を線の右の角の外に置き、2 枚目からは線に沿って左へ並べる。
 * 置けない卓では、河の 3 段目の右に続けて右へ並べる。3 段目が長くなれば、その分だけ右へずらす。
 *
 * @param riverTiles その席の河に並ぶ牌の数（鳴かれた牌は数えない）
 */
export function nukiSpot(
  index: number,
  riverTiles: number,
  { river, opponents }: TableDimensions,
): Spot {
  const depth = TILE_HEIGHT * river.tile,
    frame = river.outer + RIVER_FRAME.gap + RIVER_FRAME.width,
    rows = opponents.radius - ADDED_KAN_REACH * opponents.tile;
  if (rows - frame >= depth + 2 * NUKI_CLEARANCE)
    return {
      x: frame + NUKI_CLEARANCE + river.tile / 2 - index * river.pitchX,
      y: -(frame + NUKI_CLEARANCE + depth / 2),
    };
  const { row, column } = riverSlot(
    Math.max(riverTiles, RIVER_ROWS * RIVER_ROW_TILES) - 1,
  );
  return {
    x:
      river.start +
      (column + index) * river.pitchX +
      river.tile * (1 / 2 + (TILE_HEIGHT - 1) + NUKI_GAP + 1 / 2),
    y: -river.radius - row * river.pitchY,
  };
}

/**
 * 抜いた北の全体を囲む、席から見た範囲。まだ抜いていない席では、1 枚目を置く所。
 *
 * @param count 抜いた北の数
 */
export function nukiArea(
  count: number,
  riverTiles: number,
  dimensions: TableDimensions,
): { readonly x: Span; readonly y: Span } {
  const ends = [0, Math.max(count, 1) - 1].map((index) =>
      nukiSpot(index, riverTiles, dimensions),
    ),
    half = dimensions.river.tile / 2,
    { y } = ends[0]!;
  return {
    x: [
      Math.min(...ends.map(({ x }) => x)) - half,
      Math.max(...ends.map(({ x }) => x)) + half,
    ],
    y: [y - TILE_HEIGHT * half, y + TILE_HEIGHT * half],
  };
}
