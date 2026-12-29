import type { SeatSlot } from "../../../document/seats.ts";
import type { Layout } from "../../../layout/screenForm.ts";
import { TILE_HEIGHT } from "./metrics.ts";
import { ADDED_KAN_REACH, CALLED_ROW_WIDTH } from "./rows.ts";

/** 河の 1 段に並べる牌の数と、河の段の数。 */
export const RIVER_ROW_TILES = 6;
export const RIVER_ROWS = 3;

/** 他家の席。 */
export type OpponentSlot = Exclude<SeatSlot, "south">;
export const OPPONENT_SLOTS = ["west", "north", "east"] as const;

/** 他家の列を置ける範囲。席から見た x で、左の端から右の端まで。 */
export interface RowSlot {
  readonly left: number;
  readonly right: number;
}

export interface RiverDimensions {
  /** 牌の幅。 */
  readonly tile: number;
  /** 段の中の牌の間隔と、段の間隔。 */
  readonly pitchX: number;
  readonly pitchY: number;
  /** 段の 1 枚目の牌の中心（席から見た x）。段の 6 枚を、中央の表示の幅の真ん中に置く。 */
  readonly start: number;
  /** 卓の中心から、1 段目の牌の中心までの距離。 */
  readonly radius: number;
  /** 卓の中心から、3 段目の牌の外の端までの距離。 */
  readonly outer: number;
}

export interface OpponentDimensions {
  /** 列の牌の幅。副露 4 つの列（CALLED_ROW_WIDTH）が、この幅のままどの席の範囲にも入る。 */
  readonly tile: number;
  /** 卓の中心から、列の真ん中の線までの距離。 */
  readonly radius: number;
  /** 席ごとの、列を置ける範囲。 */
  readonly slots: Readonly<Record<OpponentSlot, RowSlot>>;
  /** 下家の最初の副露の加槓で足した牌が対面の列の幅に入るときの、対面の列の左の端。 */
  readonly besideAddedKan: number;
}

/** 卓の上の寸法。 */
export interface TableDimensions {
  /** 中央の表示の台の幅。 */
  readonly centerWidth: number;
  readonly river: RiverDimensions;
  readonly opponents: OpponentDimensions;
}

/**
 * 卓の寸法の基準にする河。中央の台のすぐ外から、幅 tile の牌を 3 段並べる。他家の列は、この河の外の端の外に置く。
 * 描く河と中央の台は、この河を share 倍に縮めた物で、縮めた分だけ列との間の卓面が広がる。
 */
const BASE_RIVER = { tile: 1.4, pitchX: 1.425, pitchY: 1.915 } as const;
const BASE_CENTER = RIVER_ROW_TILES * BASE_RIVER.tile;
/** 基準の河の、中央の台との間。 */
const CENTER_GAP = 0.3;
const BASE_OUTER =
  BASE_CENTER / 2 +
  CENTER_GAP +
  TILE_HEIGHT * BASE_RIVER.tile +
  (RIVER_ROWS - 1) * BASE_RIVER.pitchY;
/** 基準の河の外の端と、他家の列の牌の間に、少なくとも空ける距離。 */
const RIVER_GAP = 0.35;
/** 卓の角で、列の端と、隣の席の列の幅の間に空ける距離（牌の幅が 1）。 */
const CORNER_GAP = 0.1;

/**
 * 配置ごとの寸法の決め方。
 *
 * - riverTile: 河の牌の、基準の牌に対する大きさ。
 * - shrink: 中央の台と河を、卓の真ん中を中心に縮める比。
 * - clearance: 表に寝かせた牌の列を、基準の河から余分に離す距離。加槓の牌はこれに入れない。
 * - opponentTile: 範囲に入るいちばん広い牌に対する、他家の列の牌の大きさ。
 */
interface Proportions {
  readonly riverTile: number;
  readonly shrink: number;
  readonly clearance: number;
  readonly opponentTile: number;
}
/** 縦の画面の河の牌の大きさ。横長の画面では、河が手牌に比べて大きく見えすぎないよう、もっと小さくする。 */
const PORTRAIT_RIVER = 0.9;
const DESKTOP_RIVER = 0.75;
const PROPORTIONS: Readonly<Record<Layout, Proportions>> = {
  desktop: {
    riverTile: DESKTOP_RIVER,
    shrink: DESKTOP_RIVER / PORTRAIT_RIVER,
    clearance: 1,
    opponentTile: 0.78,
  },
  portrait: {
    riverTile: PORTRAIT_RIVER,
    shrink: 1,
    clearance: 0,
    opponentTile: 1,
  },
};

/**
 * 他家の席ごとの列の範囲。表に寝かせた牌も入るよう、どの列も真ん中の線から牌の縦の半分を列の幅とする。手前の左右の
 * 角は自家の手牌の側なので、上家の副露と下家の手牌は基準の河の外の端までに収める。奥の角へは上家の手牌と下家の副露を
 * 伸ばし、対面の列は両隣の列の幅に入らない所に置く。
 */
function rowSlots(radius: number, tile: number): OpponentDimensions["slots"] {
  const outer = radius + (TILE_HEIGHT / 2) * tile,
    inner = radius - (TILE_HEIGHT / 2 + CORNER_GAP) * tile;
  return {
    west: { left: -outer, right: BASE_OUTER },
    north: { left: -inner, right: inner },
    east: { left: -BASE_OUTER, right: outer },
  };
}

function measure({
  riverTile,
  shrink,
  clearance,
  opponentTile,
}: Proportions): TableDimensions {
  const tile = BASE_RIVER.tile * riverTile,
    pitchX = BASE_RIVER.pitchX * riverTile,
    pitchY = BASE_RIVER.pitchY * riverTile,
    outer = BASE_OUTER * shrink;
  const rowRadius = (tile: number) =>
    BASE_OUTER +
    RIVER_GAP +
    Math.max(ADDED_KAN_REACH * tile, (TILE_HEIGHT / 2) * tile + clearance);
  const fits = (tile: number) =>
    Object.values(rowSlots(rowRadius(tile), tile)).every(
      ({ left, right }) => right - left >= CALLED_ROW_WIDTH * tile,
    );
  // 牌を広げると、範囲より副露 4 つの列のほうが速く伸びるので、入る牌の幅には上限が 1 つある。それを二分法で求める。
  let widest = 0;
  for (let step = BASE_RIVER.tile / 2; step > 1e-15; step /= 2)
    if (fits(widest + step)) widest += step;
  const rowTile = widest * opponentTile,
    radius = rowRadius(widest);
  return {
    centerWidth: BASE_CENTER * shrink,
    river: {
      tile,
      pitchX,
      pitchY,
      start: (-(RIVER_ROW_TILES - 1) / 2) * pitchX,
      radius: outer - (TILE_HEIGHT / 2) * tile - (RIVER_ROWS - 1) * pitchY,
      outer,
    },
    opponents: {
      tile: rowTile,
      radius,
      slots: rowSlots(radius, rowTile),
      besideAddedKan: -(radius - (ADDED_KAN_REACH + CORNER_GAP) * rowTile),
    },
  };
}

export const DIMENSIONS: Readonly<Record<Layout, TableDimensions>> = {
  desktop: measure(PROPORTIONS.desktop),
  portrait: measure(PROPORTIONS.portrait),
};
