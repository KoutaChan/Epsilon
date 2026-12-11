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
  /**
   * 列の線から卓の中央の側へのずれ。ずれるのは加槓で足した牌と、手前の辺をそろえて並べる副露（卓の角に置く自家の副露）の
   * 横向きの牌で、ほかの牌は 0。
   */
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

/**
 * 副露 melds を、右の端 right から左へ並べる（最初の副露がいちばん右）。副露の中の牌の順は変えない。加槓で足した牌は
 * 鳴いた横向きの牌の奥に置き、両方の牌面が見えるようにする。frontAligned なら、横向きの牌の手前の辺を縦の牌の手前の辺に
 * そろえる。そうでなければ、横向きの牌も縦の牌と同じ線を真ん中にする。
 */
function placeMelds(
  melds: readonly Meld[],
  right: number,
  frontAligned: boolean,
): MeldPlacement[] {
  const sidewaysY = frontAligned ? -(2 / 3 - 1 / 2) : 0;
  const placements: MeldPlacement[] = [];
  let end = right;
  for (const meld of melds) {
    const start = end - meldWidth(meld);
    let offset = 0,
      calledX = 0;
    for (let index = 0; index < meld.tiles.length; index++) {
      const added = meld.type === "KAKAN" && index === meld.addedIndex;
      const sideways = index === meld.calledIndex || added;
      const tileWidth = meldTileWidth(meld, index);
      const x = added ? calledX : start + offset + tileWidth / 2;
      if (index === meld.calledIndex) calledX = x;
      placements.push({
        meld,
        index,
        x,
        y: (sideways ? sidewaysY : 0) + (added ? ADDED_KAN_OFFSET : 0),
        added,
        sideways,
      });
      if (!added) offset += tileWidth + TILE_GAP;
    }
    end = start - MELD_GAP;
  }
  return placements;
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
  return {
    handLeft: left + 0.5,
    melds: placeMelds(melds, right, false),
    width,
  };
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
 * 自家の手牌の列の、いちばん左の手牌の中心。手牌は、幅 rowWidth（対局でいちばん長い列を置く幅）の左の端（余白
 * PLAYER_ROW_MARGIN の半分の内）から並べる。副露は列に入れず、卓の右手前の角に置く（placeOwnMelds）。
 */
export function ownHandLeft(rowWidth: number): number {
  return PLAYER_ROW_CENTER - rowWidth / 2 + PLAYER_ROW_MARGIN / 2 + 1 / 2;
}

/**
 * 手前の手牌の牌面の下の辺と同じ画面の高さに映る卓面（牌の底の高さ）の線。line はその線の卓の上の y（自家の席から見た
 * 奥行き）。線の上の x は、画面で同じ x に映る手牌の列の x（rowScale × x + rowOffset）に直る。
 */
export interface HandLine {
  readonly line: number;
  readonly rowScale: number;
  readonly rowOffset: number;
}

/** 卓に置いた自家の副露。牌の x・y は自家の席から見た卓の上の所で、scale はその牌の幅。 */
export interface OwnMelds {
  readonly melds: readonly MeldPlacement[];
  readonly scale: number;
}

/**
 * 卓の右手前の角に置く自家の副露の、右の端と下家の列の線（列の卓の中央の側の端）の間（他家の列の牌の幅が 1）と、
 * 手牌のツモ牌の入る所の右の端との間（手牌の牌の幅が 1）。
 */
const OWN_MELD_GAPS = { side: 0.5, hand: 0.5 } as const;

/**
 * 自家の副露を手牌の列から外し、卓の右手前の角の、手牌と同じ高さに映る卓面に、他家の列と同じく卓のカメラで見る形で
 * 並べる。縦の牌の手前の辺を線 hand.line に置き、横向きの牌の手前の辺もそろえる。最初の副露をいちばん右にして左へ
 * 並べ、右の端は下家の列の線から離した所。加槓で足した牌は、他家の列と同じく、鳴いた横向きの牌のすぐ奥の卓面に置く。
 * 牌の幅は他家の列と同じで、手牌のツモ牌の入る所から間を空ける。
 *
 * 角に入りきらない画面（卓が画面の幅より狭く映る縦の画面）では、入る所まで右の端を延ばす。延ばすのは、自家の列を置く
 * 幅の右の端（副露を手牌の列に並べたときの右の端）まで。そこまで延ばしても入らなければ、手前の辺はそのままで縮める。
 *
 * @param rowWidth 自家の列を置く幅（対局でいちばん長い列を置く幅）。自家の副露を手牌の列に並べたときの幅
 *   （playerRowSpan）より狭くしない
 */
export function placeOwnMelds(
  melds: readonly Meld[],
  table: Pick<TableDimensions, "opponentRadius" | "opponentScale">,
  hand: HandLine,
  rowWidth: number,
): OwnMelds {
  const s = table.opponentScale,
    onLine = (rowX: number) => (rowX - hand.rowOffset) / hand.rowScale,
    corner = table.opponentRadius - (2 / 3 + OWN_MELD_GAPS.side) * s,
    // 手牌のツモ牌の入る所の右の端から間を空けた所と、自家の列を置く幅の右の端を、卓の線の上の x に直す。
    left = onLine(
      concealedTileX(13 - 3 * melds.length, true, ownHandLeft(rowWidth)) +
        1 / 2 +
        OWN_MELD_GAPS.hand,
    ),
    rowRight = onLine(PLAYER_ROW_CENTER + rowWidth / 2 - PLAYER_ROW_MARGIN / 2),
    width =
      melds.reduce((sum, meld) => sum + meldWidth(meld), 0) +
      Math.max(0, melds.length - 1) * MELD_GAP,
    right = Math.max(corner, Math.min(left + width * s, rowRight)),
    scale = width > 0 ? Math.min(s, (right - left) / width) : s,
    line = hand.line + (2 / 3) * scale;
  return {
    melds: placeMelds(melds, 0, true).map((placement) => ({
      ...placement,
      x: right + placement.x * scale,
      y: line + placement.y * scale,
    })),
    scale,
  };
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
