import type { Meld } from "@epsilon-reviewer/protocol/result";
import type { OpponentDimensions, RowSlot } from "./dimensions.ts";
import { TILE_HEIGHT } from "./metrics.ts";

// 手牌と副露の列。列の中の長さは、列の牌の幅を 1 とする。

/** 手牌の牌の間隔。 */
const HAND_PITCH = 1.012;
/** 手牌とツモ牌の間に足す長さ。 */
const DRAW_GAP = 0.48;
/** 手牌と副露の間。 */
const HAND_MELD_GAP = 0.6;
/** 副露の中の牌の間と、副露の間。 */
const TILE_GAP = 0.025;
const MELD_GAP = 0.45;
/** 加槓で足した牌を、鳴いた横向きの牌の奥へずらす長さ。 */
const ADDED_KAN_OFFSET = 1 + TILE_GAP;
/** 列の真ん中の線から、加槓で足した牌の奥の端までの長さ。列でいちばん卓の中央へ出る所。 */
export const ADDED_KAN_REACH = ADDED_KAN_OFFSET + 1 / 2;

/** 自家の列の真ん中（手牌の列の x）。 */
export const PLAYER_ROW_CENTER = 0.24;
/** 自家の列を置く幅の両端の余白の和。 */
export const PLAYER_ROW_MARGIN = 0.4;

/** 列の左の端から、手牌の index 枚目の中心までの長さ。ツモ牌は、手牌の枚数を index にして drawn を立てる。 */
function handOffset(index: number, drawn: boolean): number {
  return 1 / 2 + index * HAND_PITCH + (drawn ? DRAW_GAP : 0);
}

function meldTileWidth(meld: Meld, index: number): number {
  if (index === meld.addedIndex) return 0;
  return index === meld.calledIndex ? TILE_HEIGHT : 1;
}

function meldWidth(meld: Meld): number {
  const gaps = meld.tiles.length - 1 - (meld.addedIndex < 0 ? 0 : 1);
  return meld.tiles.reduce(
    (width, _, index) => width + meldTileWidth(meld, index),
    gaps * TILE_GAP,
  );
}

/** 副露の幅が meldWidths の列の幅。手牌は副露 1 つにつき 3 枚減り、ツモ牌の入る所は副露の数によらず空ける。 */
function widthOf(meldWidths: readonly number[]): number {
  const melds = meldWidths.length;
  return (
    handOffset(13 - 3 * melds, true) +
    1 / 2 +
    (melds ? HAND_MELD_GAP + (melds - 1) * MELD_GAP : 0) +
    meldWidths.reduce((sum, width) => sum + width, 0)
  );
}

/** 副露 melds の席の、手牌と副露を 1 つに並べた列の幅。 */
export function rowWidth(melds: readonly Meld[]): number {
  return widthOf(melds.map(meldWidth));
}

/**
 * 横向きの牌を 1 枚ずつ含む 3 枚の副露（チー・ポン・加槓）を 4 つ持つ列の幅。4 枚を横に並べる槓（大明槓・暗槓）の
 * 無い列では、これがいちばん長い。
 */
export const CALLED_ROW_WIDTH = widthOf(
  Array.from({ length: 4 }, () => TILE_HEIGHT + 2 + 2 * TILE_GAP),
);

/** 副露の牌 1 枚を置く所。x・y は、その席から見た卓の上の点。 */
export interface MeldTile {
  readonly meld: Meld;
  readonly index: number;
  readonly x: number;
  readonly y: number;
  readonly sideways: boolean;
  /** 加槓で足した牌か。鳴いた横向きの牌の奥に置き、両方の牌面が見えるようにする。 */
  readonly added: boolean;
}

/**
 * 副露を、右の端 right から左へ並べる。最初の副露がいちばん右で、副露の中の牌の順は変えない。
 *
 * @param line 縦の牌の真ん中の線
 * @param tile 牌の幅
 * @param frontAligned 横向きの牌の手前の辺を、縦の牌の手前の辺にそろえるか。そろえないときは真ん中をそろえる
 */
function layMelds(
  melds: readonly Meld[],
  right: number,
  line: number,
  tile: number,
  frontAligned: boolean,
): MeldTile[] {
  const sidewaysY = frontAligned ? 1 / 2 - TILE_HEIGHT / 2 : 0,
    tiles: MeldTile[] = [];
  let end = 0;
  for (const meld of melds) {
    const start = end - meldWidth(meld);
    let left = start,
      calledX = 0;
    for (const index of meld.tiles.keys()) {
      const added = index === meld.addedIndex,
        sideways = added || index === meld.calledIndex,
        width = meldTileWidth(meld, index),
        x = added ? calledX : left + width / 2,
        y = (sideways ? sidewaysY : 0) + (added ? ADDED_KAN_OFFSET : 0);
      if (sideways) calledX = x;
      if (!added) left += width + TILE_GAP;
      tiles.push({
        meld,
        index,
        x: right + x * tile,
        y: line + y * tile,
        sideways,
        added,
      });
    }
    end = start - MELD_GAP;
  }
  return tiles;
}

/** 他家の列を卓に置いた形。left・right は列の両端で、どの位置もその席から見た卓の上の所。 */
export interface OpponentRow extends RowSlot {
  /** 列の牌の幅。 */
  readonly tile: number;
  /** 手牌の index 枚目の中心。 */
  handX(index: number, drawn: boolean): number;
  readonly melds: readonly MeldTile[];
}

/**
 * 他家の列を範囲 slot に置く。手牌の左の端は、副露 4 つの列が範囲の右の端で終わる所で、副露の無い列を真ん中に置く
 * ときより右にはしない。はみ出す列だけ範囲の内へずらし、槓で範囲より長くなった列だけ牌を縮める。
 */
export function placeOpponentRow(
  melds: readonly Meld[],
  slot: RowSlot,
  { tile, radius }: Pick<OpponentDimensions, "tile" | "radius">,
): OpponentRow {
  const width = rowWidth(melds),
    fitted = Math.min(tile, (slot.right - slot.left) / width),
    usual = Math.min(
      slot.right - CALLED_ROW_WIDTH * tile,
      (PLAYER_ROW_CENTER - rowWidth([]) / 2) * tile,
    ),
    left = Math.min(Math.max(slot.left, usual), slot.right - width * fitted),
    right = left + width * fitted;
  return {
    left,
    right,
    tile: fitted,
    handX: (index, drawn) => left + handOffset(index, drawn) * fitted,
    melds: layMelds(melds, right, -radius, fitted, false),
  };
}

/**
 * 対面の列を置ける範囲。下家の最初の副露が加槓で、足した牌が対面の列の幅に入るときだけ、左の端をその牌の手前で
 * 止める。
 *
 * @param slot 画面に合わせた対面の範囲
 * @param east 下家の列
 */
export function oppositeSlot(
  slot: RowSlot,
  east: OpponentRow,
  { radius, tile, besideAddedKan }: OpponentDimensions,
): RowSlot {
  const first = east.melds[0]?.meld,
    added = east.melds.find((tile) => tile.added && tile.meld === first);
  if (!added) return slot;
  // 下家の列の x は卓の奥の向き。足した牌は横向きで、その向きに牌の縦の長さがある。
  const reach = added.x + (TILE_HEIGHT / 2) * east.tile;
  return reach > radius - (TILE_HEIGHT / 2) * tile
    ? { ...slot, left: Math.max(slot.left, besideAddedKan) }
    : slot;
}

/** 副露 melds の席の列を自家の列として置くのに要る幅。両端に余白を足す。 */
export function playerRowSpan(melds: readonly Meld[]): number {
  return rowWidth(melds) + PLAYER_ROW_MARGIN;
}

/** 自家の手牌の index 枚目の中心。手牌は、列を置く幅 span の左の端から並べ、副露は列に入れない。 */
export function ownHandX(index: number, drawn: boolean, span: number): number {
  return (
    PLAYER_ROW_CENTER -
    (span - PLAYER_ROW_MARGIN) / 2 +
    handOffset(index, drawn)
  );
}

/**
 * 手前の手牌の牌面の下の辺と同じ画面の高さに映る、卓面の線。line はその線の卓の上の y。線の上の x は、画面で同じ x に
 * 映る手牌の列の x（rowScale × x + rowOffset）に直る。
 */
export interface HandLine {
  readonly line: number;
  readonly rowScale: number;
  readonly rowOffset: number;
}

/** 卓に置いた自家の副露。 */
export interface OwnMelds {
  readonly tile: number;
  readonly melds: readonly MeldTile[];
}

/** 自家の副露の、下家の列の牌との間（他家の列の牌の幅が 1）と、手牌のツモ牌の入る所との間（手牌の牌の幅が 1）。 */
const OWN_MELD_GAPS = { side: 0.5, hand: 0.5 } as const;

/**
 * 自家の副露を、卓の右手前の角の、手牌と同じ高さに映る卓面に並べる。どの牌も手前の辺を線 hand.line にそろえる。
 * 牌の幅は他家の列と同じ。角に入りきらない画面では、入る所まで右の端を自家の列の端のほうへ延ばし、それでも
 * 入らなければ牌を縮める。
 *
 * @param span 自家の列を置く幅
 */
export function placeOwnMelds(
  melds: readonly Meld[],
  { radius, tile }: Pick<OpponentDimensions, "tile" | "radius">,
  hand: HandLine,
  span: number,
): OwnMelds {
  if (melds.length === 0) return { tile, melds: [] };
  const onLine = (rowX: number) => (rowX - hand.rowOffset) / hand.rowScale,
    corner = radius - (TILE_HEIGHT / 2 + OWN_MELD_GAPS.side) * tile,
    left = onLine(
      ownHandX(13 - 3 * melds.length, true, span) + 1 / 2 + OWN_MELD_GAPS.hand,
    ),
    rowRight = onLine(PLAYER_ROW_CENTER + (span - PLAYER_ROW_MARGIN) / 2),
    width =
      melds.reduce((sum, meld) => sum + meldWidth(meld), 0) +
      (melds.length - 1) * MELD_GAP,
    right = Math.max(corner, Math.min(left + width * tile, rowRight)),
    fitted = Math.min(tile, (right - left) / width);
  return {
    tile: fitted,
    melds: layMelds(
      melds,
      right,
      hand.line + (TILE_HEIGHT / 2) * fitted,
      fitted,
      true,
    ),
  };
}
