import { Box3, Vector3 } from "three";
import type { SeatSlot } from "../../../document/seats.ts";

// 卓の座標は、卓の中心が原点で、見ている席から見て x が右、y が奥、z が上。席から見た座標は、その席が手前に来るように
// 卓を回したもの。

/** 席の向き（ラジアン）。 */
const FACING: Readonly<Record<SeatSlot, number>> = {
  south: 0,
  east: Math.PI / 2,
  north: Math.PI,
  west: -Math.PI / 2,
};

/** 卓の座標の点と、そこに置く物の向き（ラジアン）。 */
export interface SeatPoint {
  readonly x: number;
  readonly y: number;
  readonly angle: number;
}

/** 席から見た点を卓の座標に直す。 */
export function seatPoint(slot: SeatSlot, x: number, y: number): SeatPoint {
  const angle = FACING[slot],
    cos = Math.cos(angle),
    sin = Math.sin(angle);
  return { x: x * cos - y * sin, y: x * sin + y * cos, angle };
}

/** 値の範囲（小さいほう、大きいほう）。 */
export type Span = readonly [low: number, high: number];

/** 席から見た箱を卓の座標に直す。席の向きは 90° の倍数なので、箱の辺は軸に沿ったまま。 */
export function seatBox(slot: SeatSlot, x: Span, y: Span, z: Span): Box3 {
  const a = seatPoint(slot, x[0], y[0]),
    b = seatPoint(slot, x[1], y[1]);
  return new Box3(
    new Vector3(Math.min(a.x, b.x), Math.min(a.y, b.y), z[0]),
    new Vector3(Math.max(a.x, b.x), Math.max(a.y, b.y), z[1]),
  );
}
