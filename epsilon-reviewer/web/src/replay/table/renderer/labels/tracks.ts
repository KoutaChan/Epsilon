import type { SeatSlot } from "../../../document/seats.ts";
import type { Composition } from "../camera/composition.ts";
import {
  LYING_TILE,
  rowBox,
  STANDING_TILE,
  type TileBox,
} from "../camera/rowView.ts";
import { screenRect, type ScreenRect, type View } from "../camera/view.ts";
import type {
  OpponentDimensions,
  OpponentSlot,
} from "../geometry/dimensions.ts";
import { placeOpponentRow } from "../geometry/rows.ts";

/** 名札の大きさ。minimum は名前を切ったときの幅、above は名札の上に出る「リーチ」の文字の高さ。 */
export interface TagSize {
  readonly width: number;
  readonly minimum: number;
  readonly height: number;
  readonly above: number;
}

/**
 * 名札を手牌の列の外側の辺に沿って置き、列の持ち主から見て右へ offset（px、負なら左へ）ずらした矩形を返す。矩形は
 * 名札そのもので、「リーチ」の文字は含めない。
 */
export type TagTrack = (offset: number) => ScreenRect;

/** 列の両端の先へ、列の外の辺を延ばす長さ（牌の幅が 1）。 */
const BEYOND_ROW = 8;

/**
 * 席の名札を置く辺。自家は手牌の下の最初の牌の左の端に、他家は副露の無い列を置くいつもの所の真ん中に揃える。
 *
 * @param gap 列の外の端と、名札と「リーチ」の文字を合わせた矩形の間
 * @param bounds 名札を置ける左右の範囲。上家と下家の名札は、列の外に収まらなければ、名前を切ってここまでに収める
 */
export function tagTrack(
  slot: SeatSlot,
  { width, minimum, height, above }: TagSize,
  gap: number,
  bounds: { readonly left: number; readonly right: number },
  table: View,
  { hand, slots }: Pick<Composition, "hand" | "slots">,
  opponents: OpponentDimensions,
): TagTrack {
  if (slot === "south")
    return (offset) => ({
      x: hand.start + offset,
      y: hand.y + hand.h + gap,
      w: width,
      h: height,
    });
  const { middle, edge } = rowEdge(slot, table, slots, opponents);
  if (slot === "north")
    return (offset) => {
      const x = middle.x + middle.w / 2 - width / 2 - offset;
      return { x, y: edge(x, x + width) - gap - height, w: width, h: height };
    };
  /** 名札の、列の外の端から画面の端までの幅 room に収まる幅。名前を切っても収まらなければ、元の幅。 */
  const fitted = (room: number) =>
    room >= minimum ? Math.min(width, room) : width;
  const top = middle.y + middle.h / 2 - height / 2;
  if (slot === "west")
    return (offset) => {
      const y = top + offset,
        right = edge(y - above, y + height) - gap,
        w = fitted(right - bounds.left);
      return { x: right - w, y, w, h: height };
    };
  return (offset) => {
    const y = top - offset,
      left = edge(y - above, y + height) + gap;
    return { x: left, y, w: fitted(bounds.right - left), h: height };
  };
}

/**
 * 他家の列の外の辺。列は斜めに映るので、外の端は、名札の来る所（対面は左右、上家と下家は上下の範囲）の牌で決める。
 *
 * @return middle は列の真ん中の牌の映る範囲、edge は画面の範囲から列の外の端を返す関数
 */
function rowEdge(
  slot: OpponentSlot,
  table: View,
  slots: Composition["slots"],
  opponents: OpponentDimensions,
) {
  const { tile } = opponents,
    { left, right } = placeOpponentRow([], slots[slot], opponents),
    rect = (x: number, box: TileBox) =>
      screenRect(table, rowBox(slot, opponents, [x, x + tile], box)),
    halves = (length: number) => Math.floor(2 * (length / tile + BEYOND_ROW)),
    tiles: ScreenRect[] = [];
  // 牌の半分ずつの矩形で取る。手牌の始まる端の 2 枚の所には、立てた牌だけが来る。
  const first = -halves(left - slots[slot].left),
    last = halves(slots[slot].right - left);
  for (let i = first; i <= last; i++) {
    const x = left + (i * tile) / 2;
    tiles.push(rect(x, STANDING_TILE));
    if (i < 0 || i > 2) tiles.push(rect(x, LYING_TILE));
  }
  return {
    middle: rect((left + right - tile) / 2, STANDING_TILE),
    edge(from: number, to: number): number {
      const near = tiles.filter(({ x, y, w, h }) =>
          slot === "north" ? x < to && x + w > from : y < to && y + h > from,
        ),
        row = near.length > 0 ? near : tiles;
      switch (slot) {
        case "north":
          return Math.min(...row.map(({ y }) => y));
        case "west":
          return Math.min(...row.map(({ x }) => x));
        case "east":
          return Math.max(...row.map(({ x, w }) => x + w));
      }
    },
  };
}
