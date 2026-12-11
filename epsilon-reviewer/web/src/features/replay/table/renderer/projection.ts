import * as THREE from "three";
import type { Layout } from "../../screen/screenForm.ts";
import {
  ADDED_KAN_REACH,
  CALLED_ROW_WIDTH,
  RIVER_ROW_TILES,
  RIVER_ROWS,
  type RowSlot,
} from "./tileLayout.ts";
import type { SeatSlot } from "./types.ts";

const angles: Readonly<Record<SeatSlot, number>> = {
  south: 0,
  east: Math.PI / 2,
  north: Math.PI,
  west: -Math.PI / 2,
};
const worldBox = new THREE.Box3();
const point = new THREE.Vector3();
const eye = new THREE.Vector3();

export interface TableDimensions {
  /**
   * 卓の寸法の基準にする牌の幅。中央の表示の大きさ、河の外の端、他家の列の置き場所と牌の幅、自分の手牌の大きさは、
   * この牌で決める。横長の画面では、中央の表示と河を、卓の真ん中を中心に縮める。
   */
  readonly tableTile: number;
  /** 河の牌の幅。基準の牌より小さく、牌の小さい分は中央の表示との間を空ける。 */
  readonly riverWidth: number;
  readonly pitchX: number;
  readonly pitchY: number;
  readonly centerWidth: number;
  readonly riverRadius: number;
  readonly riverOuter: number;
  /**
   * 基準の牌の河（縮める前の中央の表示のすぐ外から基準の牌で 3 段）の外の端。他家の列と、上家・下家の列の手前の端は、
   * この所で決める。縦の画面では河の外の端と同じ。
   */
  readonly tableRiverOuter: number;
  /**
   * 河の段の 1 枚目の牌の中心（席から見た x）。段の 6 枚を、中央の表示の幅の真ん中に置く。立直の宣言牌を横に置いた
   * 段だけ、その分が右へ伸びる。3 段目は 13 枚目から後を全部並べるので、19 枚目からは右へ伸びる。
   */
  readonly riverStart: number;
  /**
   * 他家の列の牌の幅。副露 4 つの列（CALLED_ROW_WIDTH）が、この幅のままどの席の範囲（opponentSlots）にも入る幅で、
   * 卓の基準の牌より大きくしない。横長の画面では、その幅に DESKTOP_OPPONENT_SHARE を掛ける。副露しても変わらない。
   */
  readonly opponentScale: number;
  /** 卓の中心から、他家の列の真ん中の線までの距離。横長の画面でも、牌の幅を縮める前の列の所。 */
  readonly opponentRadius: number;
  /**
   * 他家の席ごとの、列を置ける範囲（席から見た x）。手前の左右の角は自家の手牌の側なので、上家の副露と下家の手牌は
   * 手前の河の外の端までに収める。奥の左の角へは上家の手牌を、奥の右の角へは下家の副露を伸ばし、対面の列は両隣の
   * 列の幅に入らない所に置く。
   */
  readonly opponentSlots: Readonly<Record<OpponentSlot, RowSlot>>;
  /** 下家の最初の副露の加槓で足した牌が対面の列の幅に入るときの、対面の列の左の端（席から見た x）。 */
  readonly besideAddedKan: number;
}

/** 他家の席。 */
export type OpponentSlot = Exclude<SeatSlot, "south">;
/** 正規化した画面座標（-1..1）での範囲。 */
export interface Bounds {
  readonly minX: number;
  readonly minY: number;
  readonly maxX: number;
  readonly maxY: number;
}
/** 卓の左上から測った、画面上の矩形（CSS の px）。 */
export interface ScreenRect {
  readonly x: number;
  readonly y: number;
  readonly w: number;
  readonly h: number;
}
/** 卓の左上から測った、画面上の範囲の 4 辺（CSS の px）。 */
export interface ScreenExtent {
  readonly left: number;
  readonly top: number;
  readonly right: number;
  readonly bottom: number;
}

/** 画面の点を全て囲む、いちばん小さい範囲を返す。点は 1 つずつ読み、読んだ後に持たない。 */
export function screenExtent(
  points: Iterable<{ readonly x: number; readonly y: number }>,
): ScreenExtent {
  let left = Infinity,
    top = Infinity,
    right = -Infinity,
    bottom = -Infinity;
  for (const p of points) {
    left = Math.min(left, p.x);
    right = Math.max(right, p.x);
    top = Math.min(top, p.y);
    bottom = Math.max(bottom, p.y);
  }
  return { left, top, right, bottom };
}

/** 卓の寸法の基準にする牌の幅（縦の画面では他家の手牌の牌の幅）と、その牌で河を並べるときの左右・前後の間隔。 */
const TABLE_TILE = 1.4;
const TABLE_PITCH = { x: 1.425, y: 1.915 } as const;
/**
 * 河の牌の、基準の牌に対する大きさ。河の牌の間隔も同じ比で詰める。河は基準の牌の河（中央の表示のすぐ外から 3 段）と
 * 同じ所で終わり、牌の小さい分は中央の表示との間に空ける。
 */
const RIVER_SHARE = 0.9;
/**
 * 横長の画面での、河の牌の基準の牌に対する大きさ。中央の表示と河（中央の表示との間を含む）を、RIVER_SHARE の形から
 * 卓の真ん中を中心に DESKTOP_RIVER_SHARE / RIVER_SHARE 倍に縮める。他家の列の所は縮めないので、河と列の間が広がる。
 * 河が手牌に比べて大きく見えすぎないようにする。
 */
export const DESKTOP_RIVER_SHARE = 0.75;
/** 横長の画面で、他家の手牌の列を河から余分に離す距離。河のまわりに卓面をあけて、卓を広く見せる。 */
const DESKTOP_CLEARANCE = 1;
/**
 * 横長の画面で、他家の列の牌の幅に掛ける割合。列の真ん中の線は縮める前の所に残し、空いた分は河と列の間の卓面にする。
 */
const DESKTOP_OPPONENT_SHARE = 0.78;
/** 基準の牌の河の外の端と、他家の列の卓の中央の側の端の間に、少なくとも空ける距離。 */
const RIVER_GAP = 0.35;
/** 卓の角で、列の端と、隣の席の列の幅の間に空ける距離（牌の幅が 1）。 */
const CORNER_GAP = 0.1;

/**
 * 他家の席ごとの列の範囲。表に寝かせた牌も入るよう、どの列も真ん中の線から 2/3 × 牌の幅を列の幅とする。
 *
 * @param near 上家の列の右の端と下家の列の左の端（手前の基準の牌の河の外の端）
 * @param radius 卓の中心から他家の列の真ん中の線までの距離
 * @param scale 他家の列の牌の幅
 */
function opponentSlots(
  near: number,
  radius: number,
  scale: number,
): Record<OpponentSlot, RowSlot> {
  // 隣の席の列の外の端と、隣の席の列の幅に入らない所。
  const outer = radius + (2 / 3) * scale,
    inner = radius - (2 / 3 + CORNER_GAP) * scale;
  return {
    west: { left: -outer, right: near },
    north: { left: -inner, right: inner },
    east: { left: -near, right: outer },
  };
}

/** 卓の上の河と他家の列の寸法。 */
export function tableDimensions(mode: Layout): TableDimensions {
  const tableTile = TABLE_TILE,
    share = mode === "desktop" ? DESKTOP_RIVER_SHARE : RIVER_SHARE,
    // 中央の表示と河を、RIVER_SHARE の形から縮める比。
    shrink = share / RIVER_SHARE,
    riverWidth = tableTile * share,
    pitchX = TABLE_PITCH.x * share,
    pitchY = TABLE_PITCH.y * share;
  // 縮める前の中央の表示の幅。
  const baseCenter = 6 * tableTile,
    centerWidth = baseCenter * shrink;
  // 基準の牌の河（縮める前の中央の表示のすぐ外から 3 段）の外の端。他家の列はこの外に置く。
  const baseOuter =
      baseCenter / 2 +
      0.3 +
      (tableTile * 4) / 3 +
      (RIVER_ROWS - 1) * TABLE_PITCH.y,
    riverOuter = baseOuter * shrink,
    riverRadius = riverOuter - (riverWidth * 2) / 3 - (RIVER_ROWS - 1) * pitchY;
  // 加槓で足した牌も基準の牌の河の外の端から RIVER_GAP は離す。横長の画面では、副露の無い列をそこから
  // DESKTOP_CLEARANCE だけ余分に離す。
  const radius = (scale: number) =>
    baseOuter +
    RIVER_GAP +
    Math.max(
      ADDED_KAN_REACH * scale,
      mode === "desktop" ? (2 / 3) * scale + DESKTOP_CLEARANCE : 0,
    );
  // 牌の幅を広げると、範囲の伸びより列の伸びが大きいので、副露 4 つの列が入る牌の幅は 0 から上限までの 1 つの区間に
  // なる。その上限を二分法で求める。
  const fits = (scale: number) =>
    Object.values(opponentSlots(baseOuter, radius(scale), scale)).every(
      (slot) => slot.right - slot.left >= CALLED_ROW_WIDTH * scale,
    );
  let fitted = tableTile;
  if (!fits(fitted)) {
    let low = 0;
    for (let i = 0; i < 50; i++) {
      const middle = (low + fitted) / 2;
      if (fits(middle)) low = middle;
      else fitted = middle;
    }
    fitted = low;
  }
  const opponentScale =
      fitted * (mode === "desktop" ? DESKTOP_OPPONENT_SHARE : 1),
    opponentRadius = radius(fitted);
  return {
    tableTile,
    riverWidth,
    pitchX,
    pitchY,
    centerWidth,
    riverRadius,
    riverOuter,
    tableRiverOuter: baseOuter,
    riverStart: (-(RIVER_ROW_TILES - 1) / 2) * pitchX,
    opponentScale,
    opponentRadius,
    opponentSlots: opponentSlots(baseOuter, opponentRadius, opponentScale),
    besideAddedKan: -(
      opponentRadius -
      (ADDED_KAN_REACH + CORNER_GAP) * opponentScale
    ),
  };
}

/** 席から見た座標（x は右、y は奥）を卓の座標に直す。その席の向き（ラジアン）も一緒に返す。 */
export function local(seat: SeatSlot, x: number, y: number) {
  const a = angles[seat];
  return {
    x: x * Math.cos(a) - y * Math.sin(a),
    y: x * Math.sin(a) + y * Math.cos(a),
    angle: a,
  };
}

export function pointBounds(
  objects: readonly THREE.Object3D[],
  cam: THREE.Camera,
): Bounds {
  let minX = Infinity,
    minY = Infinity,
    maxX = -Infinity,
    maxY = -Infinity;
  for (const o of objects) {
    o.updateWorldMatrix(true, true);
    const b = worldBox.setFromObject(o);
    for (const x of [b.min.x, b.max.x])
      for (const y of [b.min.y, b.max.y])
        for (const z of [b.min.z, b.max.z]) {
          const p = point.set(x, y, z).project(cam);
          minX = Math.min(minX, p.x);
          maxX = Math.max(maxX, p.x);
          minY = Math.min(minY, p.y);
          maxY = Math.max(maxY, p.y);
        }
  }
  return { minX, minY, maxX, maxY };
}

export function screenBounds(
  objects: readonly THREE.Object3D[],
  camera: THREE.Camera,
  width: number,
  height: number,
): ScreenRect {
  const b = pointBounds(objects, camera);
  return {
    x: ((b.minX + 1) * width) / 2,
    y: ((1 - b.maxY) * height) / 2,
    w: ((b.maxX - b.minX) * width) / 2,
    h: ((b.maxY - b.minY) * height) / 2,
  };
}

export function projectPoint(
  p: THREE.Vector3,
  camera: THREE.Camera,
  width: number,
  height: number,
) {
  point.copy(p).project(camera);
  return { x: ((point.x + 1) * width) / 2, y: ((1 - point.y) * height) / 2 };
}

/**
 * オブジェクトが画面に映る輪郭（凸包）と、カメラからその中心までの距離を返す。輪郭は、メッシュごとの
 * バウンディングボックスの 8 隅を、箱の向きのまま画面に写して求める。そのため、傾けて立てた手牌でも、
 * ワールド座標の軸にそろえた箱と違って牌の外の角を含まない。
 * 並んだ牌の輪郭が重なる所では、目に近い牌が隣の牌の側面を隠す。手牌はどれも奥行きが同じなので、距離の近い方を
 * 上に重ねれば、見えている牌を指せる。
 */
export function screenHull(
  object: THREE.Object3D,
  camera: THREE.Camera,
  width: number,
  height: number,
) {
  object.updateWorldMatrix(true, true);
  worldBox.makeEmpty();
  const points: [number, number][] = [];
  object.traverse((child) => {
    if (!(child instanceof THREE.Mesh)) return;
    const geometry = child.geometry as THREE.BufferGeometry;
    if (!geometry.boundingBox) geometry.computeBoundingBox();
    const { min, max } = geometry.boundingBox!;
    for (const x of [min.x, max.x])
      for (const y of [min.y, max.y])
        for (const z of [min.z, max.z]) {
          point.set(x, y, z).applyMatrix4(child.matrixWorld);
          worldBox.expandByPoint(point);
          point.project(camera);
          points.push([
            ((point.x + 1) * width) / 2,
            ((1 - point.y) * height) / 2,
          ]);
        }
  });
  const distance = worldBox
    .getCenter(point)
    .distanceTo(eye.setFromMatrixPosition(camera.matrixWorld));
  return { points: convexHull(points), distance };
}

// 単調鎖法で凸包を求める。返す点は時計回り（画面の y は下向き）に並ぶ。
function convexHull(points: [number, number][]): [number, number][] {
  const sorted = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (
    o: [number, number],
    a: [number, number],
    b: [number, number],
  ) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const chain = (list: [number, number][]) => {
    const hull: [number, number][] = [];
    for (const p of list) {
      while (hull.length >= 2 && cross(hull.at(-2)!, hull.at(-1)!, p) <= 0)
        hull.pop();
      hull.push(p);
    }
    return hull.slice(0, -1);
  };
  return [...chain(sorted), ...chain(sorted.reverse())];
}
