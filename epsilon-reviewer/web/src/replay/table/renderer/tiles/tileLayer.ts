import { MathUtils } from "three";
import { slottedSeats, type SeatSlot } from "../../../document/seats.ts";
import type { Composition } from "../camera/composition.ts";
import { framingOf } from "../camera/framing.ts";
import { DIMENSIONS } from "../geometry/dimensions.ts";
import {
  oppositeSlot,
  placeOpponentRow,
  type OpponentRow,
} from "../geometry/rows.ts";
import type { TableScene } from "../scene/tableScene.ts";
import type { TableFrame } from "../types.ts";
import {
  createSeatBuilder,
  type Arrival,
  type HandPiece,
  type RiverPiece,
  type SeatTiles,
} from "./seatTiles.ts";
import type { TileFaces } from "./textures.ts";

/** 卓に置いた牌。 */
export interface PlacedTiles {
  /** この更新で作り直した席があるか。 */
  readonly rebuilt: boolean;
  /** 前の更新の後に届いたツモ牌の動き。無ければ null。 */
  readonly arrival: Arrival | null;
  readonly river: readonly RiverPiece[];
  readonly hand: readonly HandPiece[];
}

export interface TileLayer {
  /** 局面の牌を置く。作り直すのは、前の更新から置き方の変わった席だけ。 */
  update(frame: TableFrame, composition: Composition): PlacedTiles;
}

/** @param span 自家の列を置く幅 */
export function createTileLayer(
  scene: TableScene,
  faces: Pick<TileFaces, "get">,
  span: number,
): TileLayer {
  const build = createSeatBuilder(scene, faces, span);
  /** 席ごとの、置いた物と、その置き方を決めた値。 */
  const placed = new Map<
    SeatSlot,
    { readonly basis: readonly unknown[]; readonly tiles: SeatTiles }
  >();
  /** 前の更新のイベント。 */
  let shown: TableFrame["event"] | null = null;
  return {
    update(
      { state, event, viewSeat, reveal, animateDraw, screen },
      { slots, handLine },
    ) {
      const { layout } = screen,
        dimensions = DIMENSIONS[layout],
        { opponents } = dimensions,
        elevation = MathUtils.degToRad(framingOf(screen).elevation),
        seated = slottedSeats(viewSeat, state.players.length),
        eastMelds = state.players[seated[1]!.seat]!.melds;
      const rowOf = (slot: SeatSlot, seat: number): OpponentRow | null => {
        if (slot === "south") return null;
        const range =
          slot === "north"
            ? oppositeSlot(
                slots.north,
                placeOpponentRow(eastMelds, slots.east, opponents),
                opponents,
              )
            : slots[slot];
        return placeOpponentRow(state.players[seat]!.melds, range, opponents);
      };
      const drew = animateDraw && event.kind === "tsumo" && event !== shown;
      shown = event;
      let rebuilt = false,
        arrival: Arrival | null = null;
      for (const { slot, seat } of seated) {
        const player = state.players[seat]!,
          row = rowOf(slot, seat),
          discarded = event.kind === "dahai" && event.seat === seat,
          basis = [
            layout,
            viewSeat,
            reveal,
            player,
            discarded,
            ...(row ? [row.left, row.tile] : Object.values(handLine)),
          ],
          previous = placed.get(slot);
        if (previous?.basis.every((value, i) => Object.is(value, basis[i])))
          continue;
        previous?.tiles.remove();
        const tiles = build(
          {
            slot,
            seat,
            player,
            row,
            handLine,
            concealed: !reveal,
            discarded,
            drew: drew && event.seat === seat,
          },
          dimensions,
          elevation,
        );
        placed.set(slot, { basis, tiles });
        rebuilt = true;
        arrival ??= tiles.arrival;
      }
      const all = [...placed.values()].map(({ tiles }) => tiles);
      return {
        rebuilt,
        arrival,
        river: all.flatMap(({ river }) => river),
        hand: all.flatMap(({ hand }) => hand),
      };
    },
  };
}
