import type { SeatSlot } from "../../../document/seats.ts";
import { seatPoint, type SeatPoint } from "./seats.ts";

// 卓の中央の表示の寸法。表示の絵の中の位置は、表示の中心を原点に、席から見て x が右、y が手前の px で測る。

/** 表示の面の 1 辺、絵の 1 辺（px）、卓面を原点とした面の高さ。 */
export const DISPLAY = { size: 5.25, pixels: 768, z: 0.557 } as const;
/** 表示を載せる台の幅。 */
export const DISPLAY_CASE = 5.65;

/** 絵の上の四角（px）。 */
export interface DisplayBox {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

/** 点数の欄。 */
export const SCORE_BOX = { x: -177, y: 208, width: 354, height: 74 } as const;
/** 点数の欄の左の、風の印。表示の角の対角線の上に置くので、右隣の席の印は左右対称の所に来る。 */
export const WIND_BOX = { x: -316, y: 241, width: 75, height: 75 } as const;
/** リーチ棒の置き場。点数の欄と表示の縁の間に彫った溝の口で、両端は半円（corner は丸みの半径）。 */
export const RIICHI_SLOT = {
  x: -146,
  y: 316,
  width: 292,
  height: 38,
  corner: 19,
} as const;
/**
 * リーチ棒（千点棒）。置き場の真ん中に置く。corner は角の丸みの半径、dot は真ん中の赤い点の直径。thickness は、溝に
 * 沈めた棒が表示の面から出る高さ（卓の座標の長さ）。
 */
export const RIICHI_STICK = {
  x: -135,
  y: 321,
  width: 270,
  height: 28,
  corner: 4,
  dot: 14,
  thickness: 0.045,
} as const;

/** 絵の 1 px の、表示の座標での長さ。 */
export const DISPLAY_PIXEL = DISPLAY.size / DISPLAY.pixels;

/** 絵の上の、席の向きに描いた点を、表示の座標に直す。 */
export function displayPoint(slot: SeatSlot, x: number, y: number): SeatPoint {
  return seatPoint(slot, x * DISPLAY_PIXEL, -y * DISPLAY_PIXEL);
}
