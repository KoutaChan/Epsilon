import type { SeatSlot } from "../../../document/seats.ts";
import type { Composition } from "../camera/composition.ts";
import { LYING_TILE, rowBox, STANDING_TILE } from "../camera/rowView.ts";
import { screenRect, type ScreenRect, type View } from "../camera/view.ts";
import type { OpponentSlot, TableDimensions } from "../geometry/dimensions.ts";
import { TILE_BASE_Z, TILE_DEPTH, TILE_HEIGHT } from "../geometry/metrics.ts";
import { nukiSpot, riverSlot } from "../geometry/river.ts";
import { placeOpponentRow } from "../geometry/rows.ts";
import { seatBox } from "../geometry/seats.ts";

// 名札が避ける牌の場所。局面によらず、牌が最も広がったときの範囲で取るので、名札は局面ごとに動かない。

/** 1 人の河に並ぶ牌の数。3 段目に 12 枚並ぶ所までを取る。流局まで行く局でも、まずこれより長くならない。 */
const LONGEST_RIVER = 24;
/** 1 人が抜ける北の数の上限。 */
const NUKI_LIMIT = 4;
/** 他家の列を、いくつの矩形に区切るか。列は斜めに映るので、全体を囲む 1 つの矩形は牌の無い卓面まで覆う。 */
const ROW_PIECES = 12;

/** 卓に席のある人の牌が映りうる場所。 */
export function tileAreas(
  table: View,
  { hand, slots }: Pick<Composition, "hand" | "slots">,
  dimensions: TableDimensions,
  seated: readonly SeatSlot[],
): ScreenRect[] {
  const { river, opponents } = dimensions,
    areas: ScreenRect[] = [hand];
  for (const slot of seated) {
    if (slot !== "south")
      areas.push(...usualRow(table, slot, slots, opponents));
    /** 河の牌の大きさの、左の端 left・真ん中の線 y の牌。 */
    const flat = (left: number, y: number, width: number) =>
      screenRect(
        table,
        seatBox(
          slot,
          [left, left + width],
          [
            y - (TILE_HEIGHT / 2) * river.tile,
            y + (TILE_HEIGHT / 2) * river.tile,
          ],
          [TILE_BASE_Z, TILE_BASE_Z + TILE_DEPTH],
        ),
      );
    // 立直の宣言牌を横に曲げた段では、その牌と後の牌が、牌の幅の 1/3 だけ段の先へ伸びる。
    for (let i = 0; i < LONGEST_RIVER; i++) {
      const { row, column } = riverSlot(i);
      areas.push(
        flat(
          river.start + column * river.pitchX - river.tile / 2,
          -river.radius - row * river.pitchY,
          TILE_HEIGHT * river.tile,
        ),
      );
    }
    // 北を抜くのは三人打ちだけ。河の 3 段目が伸びて北が右へずれた所は、上の河の牌の矩形が覆う。
    if (seated.length === 3)
      for (let i = 0; i < NUKI_LIMIT; i++) {
        const { x, y } = nukiSpot(i, 0, dimensions);
        areas.push(flat(x - river.tile / 2, y, river.tile));
      }
  }
  return areas;
}

/** 他家の副露の無い列を置く、いつもの所。区切りごとに、立てた牌と、表に寝かせた牌の 2 つの矩形を取る。 */
function usualRow(
  table: View,
  slot: OpponentSlot,
  slots: Composition["slots"],
  opponents: TableDimensions["opponents"],
): ScreenRect[] {
  const { left, right } = placeOpponentRow([], slots[slot], opponents),
    piece = (right - left) / ROW_PIECES;
  return Array.from({ length: ROW_PIECES }, (_, i) => left + i * piece).flatMap(
    (x) =>
      [STANDING_TILE, LYING_TILE].map((tile) =>
        screenRect(table, rowBox(slot, opponents, [x, x + piece], tile)),
      ),
  );
}
