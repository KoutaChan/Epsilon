import type { Meld } from "@epsilon-reviewer/protocol/result";
import type { TableDimensions } from "./projection.ts";
import type { SeatSlot } from "./types.ts";

export const PLAYER_ROW_WIDTH = 23;
export const PLAYER_ROW_CENTER = 0.24;
/** 河の 1 段に並べる牌の数と、河の段の数。13 枚目から後は、何枚になっても 3 段目に右へ並べる。 */
export const RIVER_ROW_TILES = 6;
export const RIVER_ROWS = 3;
const HAND_PITCH = 1.012;
const DRAW_GAP = 0.48;
const HAND_MELD_GAP = 0.6;
const TILE_GAP = 0.025;
const MELD_GAP = 0.45;
const ADDED_KAN_OFFSET = 1 + TILE_GAP;
/** 列の真ん中の線から、加槓で足した牌の卓の中央の側の端までの長さ（牌の幅が 1）。列でいちばん卓の中央へ出る所。 */
export const ADDED_KAN_REACH = ADDED_KAN_OFFSET + 1 / 2;
/**
 * 河を囲む線の、河の外の端からの間（gap）と、2 本の線の間（width）。どちらも卓の上の長さで、合わせて河と他家の列の
 * 間（RIVER_GAP）に収まる。
 */
export const RIVER_FRAME = { gap: 0.1, width: 0.12 } as const;
/** 河を囲む線の内に置く北の、河の右端の横向きの牌の分に足す間隔（河の牌の幅を 1 とした比）。 */
const NUKI_GAP = 0.5;
/** 河を囲む線の外に置く北を、外の線と、列の加槓で足した牌から、少なくとも離す距離（卓の上の長さ）。 */
const NUKI_CLEARANCE = 0.12;

export interface MeldPlacement {
  readonly meld: Meld;
  readonly index: number;
  readonly x: number;
  /** 卓の中央の側へのずれ。ずれるのは加槓で足した牌だけで、ほかの牌は 0。 */
  readonly y: number;
  readonly added: boolean;
  readonly sideways: boolean;
}

export interface PlayerRow {
  readonly handLeft: number;
  readonly melds: readonly MeldPlacement[];
  readonly width: number;
}

export function concealedTileX(
  index: number,
  drawn: boolean,
  handLeft: number,
): number {
  return handLeft + index * HAND_PITCH + (drawn ? DRAW_GAP : 0);
}

/**
 * 抜いた北の index 枚目（0 から）の中心。席から見た座標（x は右、y は奥）で返す。北は副露・手牌の列とは別に卓の上に置く。
 *
 * 河を囲む線と列の間に牌を縦に置ける卓（横長の画面）では、線の外に置く。1 枚目は線の右の角の外（右の線より右で、席の側の
 * 線より席に近い所）に置き、2 枚目からは席の側の線に沿って、河の牌の間隔で左へ並べる。どの牌も、線から同じだけ離す。
 *
 * 置けない卓（縦の画面）では、線の内の、その席の河と下家の河の間の隅に、河の 3 段目と同じ奥行きで、河の牌の間隔で右へ
 * 並べる。3 段目の右の端からは、横向きの立直の宣言牌の分と間隔を空ける。3 段目が RIVER_ROW_TILES 枚より長くなったら、
 * 北もその分だけ右へずらし、伸びた牌の後ろに続ける。
 *
 * @param riverTiles その席の河に並ぶ牌の数（鳴かれた牌は数えない）
 */
export function nukiTilePosition(
  index: number,
  riverTiles: number,
  table: Pick<
    TableDimensions,
    | "riverStart"
    | "pitchX"
    | "pitchY"
    | "riverWidth"
    | "riverRadius"
    | "riverOuter"
    | "opponentRadius"
    | "opponentScale"
  >,
): { x: number; y: number } {
  const depth = (4 / 3) * table.riverWidth,
    // 河を囲む外の線と、列でいちばん卓の中央へ出る所（加槓で足した牌の端）。
    frame = table.riverOuter + RIVER_FRAME.gap + RIVER_FRAME.width,
    rows = table.opponentRadius - ADDED_KAN_REACH * table.opponentScale;
  if (rows - frame >= depth + 2 * NUKI_CLEARANCE)
    return {
      x: frame + NUKI_CLEARANCE + table.riverWidth / 2 - index * table.pitchX,
      y: -(frame + NUKI_CLEARANCE + depth / 2),
    };
  // 3 段目の右の端の牌。3 段目が 6 枚に足りなければ、6 枚目の所。
  const tiles = Math.max(riverTiles, RIVER_ROWS * RIVER_ROW_TILES),
    last = riverSlot(tiles - 1),
    riverRight =
      table.riverStart + last.column * table.pitchX + table.riverWidth / 2;
  return {
    x:
      riverRight +
      table.riverWidth * (1 / 3 + NUKI_GAP + 1 / 2) +
      index * table.pitchX,
    y: -table.riverRadius - last.row * table.pitchY,
  };
}

function meldTileWidth(meld: Meld, index: number): number {
  if (meld.type === "KAKAN" && index === meld.addedIndex) return 0;
  return index === meld.calledIndex ? 4 / 3 : 1;
}

function meldWidth(meld: Meld): number {
  const baseCount = meld.tiles.length - (meld.type === "KAKAN" ? 1 : 0);
  let width = (baseCount - 1) * TILE_GAP;
  for (let index = 0; index < meld.tiles.length; index++)
    width += meldTileWidth(meld, index);
  return width;
}

/**
 * 河に並ぶ index 枚目（0 から数え、鳴かれた牌は数えない）の牌の段（0 から、卓の中央の側が 0）と、段の中の位置（0 から、
 * 左の端が 0）。1 段目と 2 段目には RIVER_ROW_TILES 枚ずつ並べ、13 枚目から後は全部 3 段目に並べる。
 */
export function riverSlot(index: number): {
  readonly row: number;
  readonly column: number;
} {
  const row = Math.min(Math.floor(index / RIVER_ROW_TILES), RIVER_ROWS - 1);
  return { row, column: index - row * RIVER_ROW_TILES };
}

/** 副露の幅が meldWidths の列の幅。手牌は副露 1 つにつき 3 枚減り、ツモ牌の入る所は副露の数によらず空ける。 */
function rowWidthOf(meldWidths: readonly number[]): number {
  return (
    (13 - 3 * meldWidths.length) * HAND_PITCH +
    1 +
    DRAW_GAP +
    (meldWidths.length ? HAND_MELD_GAP : 0) +
    meldWidths.reduce((sum, width) => sum + width, 0) +
    Math.max(0, meldWidths.length - 1) * MELD_GAP
  );
}

export function measurePlayerRowWidth(melds: readonly Meld[]): number {
  return rowWidthOf(melds.map(meldWidth));
}

/**
 * 横向きの牌を 1 枚ずつ含む 3 枚の副露（チー・ポン・加槓）を 4 つ持つ列の幅。4 枚を横に並べる槓（大明槓・暗槓）の
 * 無い列では、これがいちばん長い。
 */
export const CALLED_ROW_WIDTH = rowWidthOf(
  Array.from({ length: 4 }, () => 4 / 3 + 2 + 2 * TILE_GAP),
);

/** 列を置く幅に足す、牌の列の外の余白。 */
export const PLAYER_ROW_MARGIN = 0.4;

/** 副露 melds の席の列を置くのに要る幅。牌の列の幅に余白を足した長さ。 */
export function playerRowSpan(melds: readonly Meld[]): number {
  return measurePlayerRowWidth(melds) + PLAYER_ROW_MARGIN;
}

// 最初の副露は対局を通して同じ右端に置き、後の副露はその左へ足していく。副露の中の牌の順は変えない。
export function layoutPlayerRow(
  melds: readonly Meld[],
  rowWidth = PLAYER_ROW_WIDTH,
): PlayerRow {
  const width = measurePlayerRowWidth(melds);
  const handWidth = (13 - 3 * melds.length) * HAND_PITCH + 1 + DRAW_GAP;
  const right = PLAYER_ROW_CENTER + rowWidth / 2;
  // 手牌はツモ枠を含めて中央に置く。副露に重なるときだけ、重なる分を左へずらす。
  const left = Math.min(PLAYER_ROW_CENTER - handWidth / 2, right - width);
  const placements: MeldPlacement[] = [];
  let end = right;
  for (const meld of melds) {
    const start = end - meldWidth(meld);
    let offset = 0,
      calledX = 0;
    for (let index = 0; index < meld.tiles.length; index++) {
      const added = meld.type === "KAKAN" && index === meld.addedIndex;
      const tileWidth = meldTileWidth(meld, index);
      const x = added ? calledX : start + offset + tileWidth / 2;
      if (index === meld.calledIndex) calledX = x;
      // 加槓で足した牌は鳴いた横向きの牌の奥に置き、両方の牌面が見えるようにする。
      placements.push({
        meld,
        index,
        x,
        y: added ? ADDED_KAN_OFFSET : 0,
        added,
        sideways: index === meld.calledIndex || added,
      });
      if (!added) offset += tileWidth + TILE_GAP;
    }
    end = start - MELD_GAP;
  }
  return { handLeft: left + 0.5, melds: placements, width };
}

/** 列を卓に置く形。 */
export interface PlacedRow {
  /** 列の中の並び。 */
  readonly row: PlayerRow;
  /** 列の牌の幅（列の中の長さ 1 が、卓の上でいくつになるか）。 */
  readonly scale: number;
  /** 列の中の x を、席から見た卓の上の x に直す。 */
  readonly x: (rowX: number) => number;
}

/** 他家の列を置ける範囲。席から見た卓の上の x（右が正）で、左の端 left から右の端 right まで。 */
export interface RowSlot {
  readonly left: number;
  readonly right: number;
}

/**
 * 副露 melds の他家の列を、範囲 slot に牌の幅 scale で置く。手牌と副露は間を詰めて 1 つの列にし（最初の副露がいちばん
 * 右）、手牌の左の端を席の左寄りの決まった所に置く。決まった所は、副露 4 つの列が範囲の右の端で終わる所で、副露の無い
 * 列を真ん中に置くときより右にはしない。範囲からはみ出す列だけ、はみ出す分を範囲の内へずらす。槓で範囲より長くなった
 * 列だけ、その席の牌を範囲に収まるまで縮める。
 */
export function placeOpponentRow(
  melds: readonly Meld[],
  slot: RowSlot,
  scale: number,
): PlacedRow {
  const width = measurePlayerRowWidth(melds),
    fitted = Math.min(scale, (slot.right - slot.left) / width),
    start = Math.max(
      slot.left,
      Math.min(
        slot.right - CALLED_ROW_WIDTH * scale,
        (PLAYER_ROW_CENTER - measurePlayerRowWidth([]) / 2) * scale,
      ),
    ),
    left = Math.min(
      Math.max(start / fitted, slot.left / fitted),
      slot.right / fitted - width,
    );
  // 列の右の端（left + width）が、layoutPlayerRow の右の端（PLAYER_ROW_CENTER + rowWidth / 2）に来る幅で並べる。
  return {
    row: layoutPlayerRow(melds, 2 * (left + width - PLAYER_ROW_CENTER)),
    scale: fitted,
    x: (rowX) => rowX * fitted,
  };
}

/**
 * 自家の副露 melds の列を、幅 rowWidth（対局でいちばん長い列を置く幅）の中に置く。手牌と副露は間を詰めて 1 つの列にし、
 * 手牌の左の端を幅の左の端（余白 PLAYER_ROW_MARGIN の半分の内）に置く。
 */
export function layoutOwnRow(
  melds: readonly Meld[],
  rowWidth: number,
): PlayerRow {
  const left = PLAYER_ROW_CENTER - rowWidth / 2 + PLAYER_ROW_MARGIN / 2;
  return layoutPlayerRow(
    melds,
    2 * (left + measurePlayerRowWidth(melds) - PLAYER_ROW_CENTER),
  );
}

/**
 * 他家の席 seat の列を置く範囲。下家の最初の副露の加槓で足した牌が対面の列の幅に入るときだけ、対面の列の左の端を
 * その牌の手前で止める。
 *
 * @param slots 画面に合わせた席ごとの範囲
 * @param eastMelds 下家の副露
 */
export function opponentRowSlot(
  seat: Exclude<SeatSlot, "south">,
  slots: Readonly<Record<Exclude<SeatSlot, "south">, RowSlot>>,
  dimensions: TableDimensions,
  eastMelds: readonly Meld[],
): RowSlot {
  const slot = slots[seat],
    first = eastMelds[0];
  if (seat !== "north" || first?.type !== "KAKAN") return slot;
  const s = dimensions.opponentScale,
    east = placeOpponentRow(eastMelds, slots.east, s),
    added = east.row.melds.find((p) => p.meld === first && p.added)!;
  // 下家の列の x は卓の奥の向き。足した牌は横向きで、列の向きに 4/3 枚の長さがある。
  const reach = east.x(added.x) + (2 / 3) * east.scale;
  return reach > dimensions.opponentRadius - (2 / 3) * s
    ? { ...slot, left: Math.max(slot.left, dimensions.besideAddedKan) }
    : slot;
}

/** 他家の列を置いた所（席から見た x）。左の端は手牌の左の端、右の端は最初の副露の右の端かツモ牌の入る所の右の端。 */
export function placedRowExtent(
  placed: PlacedRow,
  melds: readonly Meld[],
): RowSlot {
  const left = placed.x(placed.row.handLeft - 0.5);
  return { left, right: left + measurePlayerRowWidth(melds) * placed.scale };
}
