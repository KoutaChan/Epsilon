import { Box3, MathUtils, Vector3 } from "three";
import { HAND_FACE, TILE_BASE_Z } from "../geometry/metrics.ts";
import {
  ownHandX,
  PLAYER_ROW_CENTER,
  type HandLine,
} from "../geometry/rows.ts";
import {
  onPlane,
  screenRect,
  toScreen,
  type ScreenRect,
  type View,
} from "./view.ts";

// 手前の手牌を映すカメラ。小さい画角で遠くから映すので、どの牌も同じ長方形に映り、牌の頭の厚みも同じだけ見える。

/** 仰角（ラジアン）と、見る点。 */
const ELEVATION = MathUtils.degToRad(40);
const TARGET = new Vector3(0.22, 0, 0.72);
/** 縦の画角（度）と、見る点から手前の面・奥の面までの距離。 */
const FOV = 2;
const DEPTH = 10;
/** 列の幅を合わせるのをやめる誤差の割合と、合わせ直す回数の上限。 */
const TOLERANCE = 1e-4;
const ADJUSTMENTS = 6;

export interface HandRow {
  /** 列を置く幅が画面で width（px）に映るまでカメラの距離を合わせ、手牌を囲む箱の映る範囲を返す。 */
  fit(width: number): ScreenRect;
  /** 牌の下の端が映る高さ。牌面の下の辺の、真下の卓面で測る。 */
  bottom(): number;
  /** 最初の牌の左の端。 */
  start(): number;
  /** 牌面の下の辺と同じ高さに映る、卓面の線。 */
  lineOn(table: View): HandLine;
}

/**
 * 手前の手牌の列をカメラに収める。
 *
 * @param span 自家の列を置く幅
 */
export function createHandRow(view: View, span: number): HandRow {
  const { camera } = view,
    box = new Box3(
      new Vector3(PLAYER_ROW_CENTER - span / 2, -1.09, TILE_BASE_Z),
      new Vector3(PLAYER_ROW_CENTER + span / 2, 0.69, TILE_BASE_Z + 1.48),
    );
  let distance = span / (2 * Math.tan(MathUtils.degToRad(FOV) / 2));
  camera.fov = FOV;
  function aim(): ScreenRect {
    camera.position.set(
      TARGET.x,
      -Math.cos(ELEVATION) * distance,
      TARGET.z + Math.sin(ELEVATION) * distance,
    );
    camera.lookAt(TARGET);
    camera.near = Math.max(0.1, distance - DEPTH);
    camera.far = distance + DEPTH;
    camera.updateMatrixWorld();
    camera.updateProjectionMatrix();
    return screenRect(view, box);
  }
  return {
    fit(width) {
      let row = aim();
      for (
        let i = 0;
        i < ADJUSTMENTS && Math.abs(row.w / width - 1) >= TOLERANCE;
        i++
      ) {
        distance *= row.w / width;
        row = aim();
      }
      return row;
    },
    bottom: () =>
      toScreen(view, PLAYER_ROW_CENTER, -HAND_FACE.reach, TILE_BASE_Z).y,
    start: () =>
      toScreen(
        view,
        ownHandX(0, false, span) - 1 / 2,
        -HAND_FACE.reach,
        TILE_BASE_Z,
      ).x,
    lineOn(table) {
      const onRow = (x: number) =>
          toScreen(view, x, -HAND_FACE.reach, TILE_BASE_Z + HAND_FACE.lift),
        { y } = onRow(PLAYER_ROW_CENTER),
        line = onPlane(table, { x: table.width / 2, y }, TILE_BASE_Z).y;
      // 卓のカメラは左右に傾けないので、線の上の x も手牌の列の x も、画面の x に 1 次で映る。
      const onLine = (x: number) => toScreen(table, x, line, TILE_BASE_Z).x,
        rowUnit = onRow(1).x - onRow(0).x;
      return {
        line,
        rowScale: (onLine(1) - onLine(0)) / rowUnit,
        rowOffset: (onLine(0) - onRow(0).x) / rowUnit,
      };
    },
  };
}
