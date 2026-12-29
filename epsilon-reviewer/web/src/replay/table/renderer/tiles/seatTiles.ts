import type { PlayerState } from "@epsilon-reviewer/protocol/result";
import { Group, type Object3D } from "three";
import { BACK, meldFace } from "../../../../ui/tileAssets.ts";
import type { SeatSlot } from "../../../document/seats.ts";
import type { TableDimensions } from "../geometry/dimensions.ts";
import { DRAW_LIFT, HAND_TILT, TILE_BASE_Z } from "../geometry/metrics.ts";
import { nukiSpot, placeRiver } from "../geometry/river.ts";
import {
  ownHandX,
  placeOwnMelds,
  type HandLine,
  type MeldTile,
  type OpponentRow,
} from "../geometry/rows.ts";
import { seatPoint } from "../geometry/seats.ts";
import type { TableScene } from "../scene/tableScene.ts";
import { createMarks } from "./marks.ts";
import { createStickMaker } from "./riichiStick.ts";
import type { TileFaces } from "./textures.ts";
import { createTileMaker } from "./tile.ts";

/** 河の牌 1 枚。seat は絶対の席、index は河の中の位置（鳴かれた牌も数える）。 */
export interface RiverPiece {
  readonly tile: Object3D;
  readonly seat: number;
  readonly index: number;
}

/** 見ている席の手牌 1 枚。index は並びの中の位置で、ツモ牌は手牌の枚数になる。 */
export interface HandPiece {
  readonly tile: Object3D;
  readonly index: number;
}

/** 今届いたツモ牌を、動かして置く。remaining は 1（動き始め）から 0（置いた所）まで。 */
export type Arrival = (remaining: number) => void;

/** 1 席に置く物。 */
export interface SeatContents {
  readonly slot: SeatSlot;
  readonly seat: number;
  readonly player: PlayerState;
  /** 他家の列。見ている席は null。 */
  readonly row: OpponentRow | null;
  /** 自家の副露を並べる線。 */
  readonly handLine: HandLine;
  /** 他家の手牌を伏せるか。 */
  readonly concealed: boolean;
  /** 最後の打牌に印を付けるか。 */
  readonly discarded: boolean;
  /** ツモ牌が今届いたか。 */
  readonly drew: boolean;
}

/** 1 席ぶんの描画のオブジェクト。 */
export interface SeatTiles {
  readonly river: readonly RiverPiece[];
  readonly hand: readonly HandPiece[];
  readonly arrival: Arrival | null;
  remove(): void;
}

/** ツモ牌を届かせる。自家の牌は操作バーに掛からないよう手前から入れ、他家の牌は卓の上で持ち上げてから置く。 */
function arrivalOf(tile: Object3D, own: boolean): Arrival {
  const { y, z } = tile.position;
  return (remaining) => {
    const offset = remaining ** 2 * DRAW_LIFT;
    if (own) tile.position.y = y - offset;
    else tile.position.z = z + offset;
  };
}

/**
 * 1 席ぶんの牌とリーチ棒を作って、シーンに置く関数を返す。
 *
 * @param span 自家の列を置く幅
 */
export function createSeatBuilder(
  { resources, materials, table, hand, display }: TableScene,
  faces: Pick<TileFaces, "get">,
  span: number,
) {
  const makeTile = createTileMaker(resources, materials, faces),
    makeStick = createStickMaker(resources, materials),
    marks = createMarks(resources);

  return (
    {
      slot,
      seat,
      player,
      row,
      handLine,
      concealed,
      discarded,
      drew,
    }: SeatContents,
    dimensions: TableDimensions,
    elevation: number,
  ): SeatTiles => {
    const { river: riverSize, opponents } = dimensions,
      onTable = new Group(),
      inHand = new Group(),
      onDisplay = new Group(),
      river: RiverPiece[] = [],
      handPieces: HandPiece[] = [];
    let arrival: Arrival | null = null;

    /** 席から見た点に、席の向き（sideways なら横向き）で置く。 */
    function lay(object: Object3D, x: number, y: number, sideways = false) {
      const at = seatPoint(slot, x, y);
      object.position.x = at.x;
      object.position.y = at.y;
      object.rotation.z = at.angle + (sideways ? Math.PI / 2 : 0);
      onTable.add(object);
    }

    function layHand() {
      const count = player.hand.length + (player.draw ? 1 : 0);
      for (let index = 0; index < count; index++) {
        const drawn = index === player.hand.length,
          face = drawn ? player.draw! : player.hand[index]!;
        let tile: Object3D;
        if (row) {
          const x = row.handX(index, drawn);
          tile = concealed
            ? makeTile({ face: BACK, tilt: Math.PI / 2 })
            : makeTile({ face });
          tile.scale.setScalar(row.tile);
          lay(tile, x, -opponents.radius);
          if (drawn) {
            const ring = marks.draw(row.tile);
            lay(ring, x, -opponents.radius);
            ring.rotation.z = 0;
          }
        } else {
          tile = makeTile({ face, tilt: HAND_TILT });
          tile.position.x = ownHandX(index, drawn, span);
          inHand.add(tile);
          handPieces.push({ tile, index });
        }
        tile.position.z = TILE_BASE_Z;
        if (drawn && drew) arrival = arrivalOf(tile, row === null);
      }
    }

    /** 河の牌と同じ大きさの牌を置く。 */
    function layFlat(tile: Object3D, x: number, y: number, sideways = false) {
      tile.scale.set(riverSize.tile, riverSize.tile, 1);
      lay(tile, x, y, sideways);
      tile.position.z = TILE_BASE_Z;
    }

    function layRiver() {
      const placed = placeRiver(player.river, riverSize);
      for (const { index, x, y, sideways } of placed) {
        const { tile: face, tsumogiri } = player.river[index]!,
          tile = makeTile({ face, tsumogiri });
        layFlat(tile, x, y, sideways);
        river.push({ tile, seat, index });
        if (discarded && index === player.river.length - 1)
          lay(marks.discard(riverSize.tile), x, y, sideways);
      }
      for (let i = 0; i < player.nuki; i++) {
        const { x, y } = nukiSpot(i, placed.length, dimensions);
        layFlat(makeTile({ face: "N" }), x, y);
      }
    }

    function layMelds(melds: readonly MeldTile[], size: number) {
      for (const { meld, index, x, y, sideways } of melds) {
        const tile = makeTile({ face: meldFace(meld, index) }),
          contact = marks.contact(size);
        tile.scale.setScalar(size);
        lay(tile, x, y, sideways);
        tile.position.z = TILE_BASE_Z;
        lay(contact, x, y, sideways);
        // 影は、カメラの側へ少しずらす。
        contact.position.y -= 0.035;
      }
    }

    layHand();
    layRiver();
    if (row) layMelds(row.melds, row.tile);
    else {
      const own = placeOwnMelds(player.melds, opponents, handLine, span);
      for (const ground of marks.ground(own.melds, own.tile))
        onTable.add(ground);
      layMelds(own.melds, own.tile);
    }
    if (player.riichi) onDisplay.add(makeStick(slot, dimensions, elevation));
    table.scene.add(onTable);
    hand.scene.add(inHand);
    display.group.add(onDisplay);
    return {
      river,
      hand: handPieces,
      arrival,
      remove() {
        for (const layer of [onTable, inHand, onDisplay])
          layer.removeFromParent();
      },
    };
  };
}
