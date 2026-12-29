import * as THREE from "three";
import type { Resources, RingShape } from "./resources.ts";
import type { TableMaterials } from "./scene.ts";
import { FELT_CORNER, FELT_SIZE } from "./tableMetrics.ts";

/** 土台の 1 辺と、角の丸みの半径。 */
const BASE_SIZE = 30.7,
  BASE_CORNER = 0.65;
/** 縁が土台の外へ出る長さ。 */
const RAIL_OVERHANG = 0.16;
/** 卓面のふちと縁の穴の間。卓面のまわりに、この幅で黒い底が見える。 */
const FELT_GAP = 0.165;
/** 細い線の幅と、線が縁の穴の壁から内へ出る長さ。 */
const TRIM_WIDTH = 0.075,
  TRIM_LIP = 0.0275;

/** 角の丸い正方形の箱の形。z は卓面を原点とした底の高さ。 */
interface SquareBox {
  readonly size: number;
  readonly depth: number;
  readonly corner: number;
  readonly bevel: number;
  readonly z: number;
}

/** 卓の土台。上の面は卓面の高さで、黒い底の上の面より低い。 */
const TABLE_BASE = {
  size: BASE_SIZE,
  depth: 1.15,
  corner: BASE_CORNER,
  bevel: 0.18,
  z: -1.15,
} as const satisfies SquareBox;

/** 卓面の下に敷く黒い底。卓面と縁の間には、この底だけが見える。 */
const TABLE_BED = {
  size: 28.6,
  depth: 0.17,
  corner: 0.5,
  bevel: 0.05,
  z: -0.12,
} as const satisfies SquareBox;

/**
 * 卓の縁。卓面を囲んで 1 周する輪で、角でも切れない。穴は卓面のふちから FELT_GAP だけ離して卓面と同じ形に開け、
 * 外は土台の外へ RAIL_OVERHANG だけ出す。角の丸みは、穴は卓面の角と、外は土台の角と中心を揃える。z は卓面を原点と
 * した底の高さ。
 */
export const TABLE_RAIL = {
  size: BASE_SIZE + 2 * RAIL_OVERHANG,
  hole: FELT_SIZE + 2 * FELT_GAP,
  depth: 0.52,
  corner: BASE_CORNER + RAIL_OVERHANG,
  holeCorner: FELT_CORNER + FELT_GAP,
  bevel: 0.13,
  z: -0.05,
} as const satisfies RingShape & { z: number };

/** 縁の穴の壁に沿って 1 周する細い線。壁から内へ TRIM_LIP だけ出る。z は卓面を原点とした底の高さ。 */
export const TABLE_TRIM = {
  size: TABLE_RAIL.hole - 2 * TRIM_LIP + 2 * TRIM_WIDTH,
  hole: TABLE_RAIL.hole - 2 * TRIM_LIP,
  depth: 0.07,
  corner: TABLE_RAIL.holeCorner - TRIM_LIP + TRIM_WIDTH,
  holeCorner: TABLE_RAIL.holeCorner - TRIM_LIP,
  bevel: 0.014,
  z: 0.12,
} as const satisfies RingShape & { z: number };

/** 卓の枠を作る。土台と、卓面の下に敷く黒い底に、縁と細い線の輪を載せる。 */
export function createTableRim(
  resources: Resources,
  materials: Pick<TableMaterials, "rail" | "trim" | "black">,
): THREE.Group {
  const frame = new THREE.Group();
  const box = (shape: SquareBox, material: THREE.Material) =>
    resources.mesh(
      shape.size,
      shape.size,
      shape.depth,
      shape.corner,
      shape.bevel,
      material,
      0,
      0,
      shape.z,
      frame,
    );
  box(TABLE_BASE, materials.rail);
  box(TABLE_BED, materials.black);
  resources.ring(TABLE_RAIL, materials.rail, TABLE_RAIL.z, frame);
  resources.ring(TABLE_TRIM, materials.trim, TABLE_TRIM.z, frame);
  return frame;
}
