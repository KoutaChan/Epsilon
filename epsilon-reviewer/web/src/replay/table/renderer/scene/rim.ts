import { Group, type Material } from "three";
import { FELT } from "../geometry/metrics.ts";
import type { TableMaterials } from "./materials.ts";
import type { Resources, RingShape } from "./resources.ts";

// 卓の枠。土台と、卓面の下に敷く黒い底に、縁と細い線の輪を載せる。z は、卓面を原点とした底の高さ。

/** 土台の 1 辺と、角の丸みの半径。 */
const BASE = { size: 30.7, corner: 0.65 } as const;
/** 縁が土台の外へ出る長さ。 */
const RAIL_OVERHANG = 0.16;
/** 卓面のふちと縁の穴の間。卓面のまわりに、この幅で黒い底が見える。 */
const FELT_GAP = 0.165;
/** 細い線の幅と、線が縁の穴の壁から内へ出る長さ。 */
const TRIM = { width: 0.075, lip: 0.0275 } as const;

interface Placed {
  readonly z: number;
}

/** 卓面を囲んで 1 周する縁。角の丸みは、穴は卓面の角と、外は土台の角と中心を揃える。 */
const RAIL: RingShape & Placed = {
  size: BASE.size + 2 * RAIL_OVERHANG,
  hole: FELT.size + 2 * FELT_GAP,
  depth: 0.52,
  corner: BASE.corner + RAIL_OVERHANG,
  holeCorner: FELT.corner + FELT_GAP,
  bevel: 0.13,
  z: -0.05,
};
/** 縁の穴の壁に沿って 1 周する細い線。 */
const TRIM_LINE: RingShape & Placed = {
  size: RAIL.hole - 2 * TRIM.lip + 2 * TRIM.width,
  hole: RAIL.hole - 2 * TRIM.lip,
  depth: 0.07,
  corner: RAIL.holeCorner - TRIM.lip + TRIM.width,
  holeCorner: RAIL.holeCorner - TRIM.lip,
  bevel: 0.014,
  z: 0.12,
};

/** 卓の枠を作る。 */
export function createRim(
  { box, ring }: Resources,
  { rail, trim, black }: TableMaterials,
): Group {
  const rim = new Group();
  const square = (
    { size, corner }: { size: number; corner: number },
    depth: number,
    bevel: number,
    z: number,
    material: Material,
  ) => {
    const mesh = box(
      { width: size, height: size, depth, corner, bevel },
      material,
    );
    mesh.position.z = z;
    rim.add(mesh);
  };
  const loop = (shape: RingShape & Placed, material: Material) => {
    const mesh = ring(shape, material);
    mesh.position.z = shape.z;
    rim.add(mesh);
  };
  // 土台の上の面は卓面の高さで、黒い底の上の面より低い。
  square(BASE, 1.15, 0.18, -1.15, rail);
  square({ size: 28.6, corner: 0.5 }, 0.17, 0.05, -0.12, black);
  loop(RAIL, rail);
  loop(TRIM_LINE, trim);
  return rim;
}
