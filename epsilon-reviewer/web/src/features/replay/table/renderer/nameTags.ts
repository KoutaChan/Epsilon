import type { ScreenForm } from "../../screen/screenForm.ts";
import type { ScreenRect } from "./projection.ts";
import type { SeatSlot } from "./types.ts";

/** 名札の左上を置く点（卓の左上から、px）。 */
export type Spot = readonly [x: number, y: number];

/** 名札 1 枚の置き場所を決めるときに見るもの。矩形は卓の左上から測る（px）。 */
export interface TagSite {
  /** 卓の幅。 */
  readonly width: number;
  /** 卓の高さ。 */
  readonly height: number;
  /** その席の手牌の列。 */
  readonly row: ScreenRect;
  /** 名札の幅と高さ。 */
  readonly tag: { readonly w: number; readonly h: number };
  /** ドラ表示。 */
  readonly dora: ScreenRect;
  /** 操作バー。 */
  readonly playback: ScreenRect;
}

/** 名札の大きさ（px）。 */
export interface TagBox {
  /** 幅。null の名札は、名前を省略せずに中身の幅に合わせる。 */
  readonly width: number | null;
  readonly height: number;
  /** 画面の左右の端との間の下限。 */
  readonly edge: number;
}

/** 候補欄の上端を決めるときに見るもの（px）。 */
export interface CandidateSite {
  /** 卓の高さ。 */
  readonly height: number;
  /** 上家（画面の左の席）の名札の下端。 */
  readonly tagBottom: number;
  /** 手前の手牌の上端。 */
  readonly handTop: number;
  /** 候補欄の高さ。 */
  readonly candidatesHeight: number;
  /** PC の画面の部品の縮尺。 */
  readonly scale: number;
}

type Spots = (site: TagSite) => readonly Spot[];

/** 画面の形ごとの、名札の大きさと置き方。 */
export interface NameTagRules {
  /**
   * 名札の大きさ。
   *
   * @param scale PC の画面の部品の縮尺
   */
  size(seat: SeatSlot, scale: number): TagBox;
  /** 席ごとの置き場所の候補。先の物ほど優先する。 */
  readonly spots: Readonly<Record<SeatSlot, Spots>>;
  /** 名札を手牌に近い側の端で留めるか。留めると、立直の印で名札が広がっても手牌の側へ伸びない。 */
  readonly anchored: boolean;
  /** 見ている席の名札を、手前の手牌の囲みに重ねてよいか。囲みが牌の手前に余白を持つ形で true にする。 */
  readonly overlapsOwnRow: boolean;
  /** もしもの欄が開く場所（ドラ表示と左右対称の所）を、閉じている間も空けておくか。 */
  readonly reservesPanel: boolean;
  /** 卓の左に重ねる候補欄の上端。候補欄を卓に重ねない形は null。 */
  readonly candidatesTop: ((site: CandidateSite) => number) | null;
}

// 手牌の列から見た名札の位置。
const left = (s: TagSite) => s.row.x - s.tag.w - 10;
const right = (s: TagSite) => s.row.x + s.row.w + 10;
const centered = (s: TagSite) => s.row.x + s.row.w / 2 - s.tag.w / 2;
const above = (s: TagSite) => s.row.y - s.tag.h - 8;
const below = (s: TagSite) => s.row.y + s.row.h + 8;
/** 名札の上下の真ん中を、列の上から share（0〜1）の高さに合わせる。 */
const level = (s: TagSite, share: number) =>
  s.row.y + s.row.h * share - s.tag.h / 2;

const inOrder =
  (...lists: readonly Spots[]): Spots =>
  (site) =>
    lists.flatMap((list) => list(site));

/** 上家: 手牌の列の左。左が画面の端でふさがっていれば、列の卓の内側（手前の端の近く）か、列の上か下。 */
const besideWest: Spots = (s) => [
  [left(s), level(s, 0.5)],
  [left(s), level(s, 0.75)],
  [left(s), level(s, 0.25)],
  [right(s), level(s, 0.75)],
  [centered(s), above(s)],
  [centered(s), below(s)],
];
/** 下家: 手牌の列の右。右がもしもの欄や画面の端でふさがっていれば、列の下か上か、卓の内側。 */
const besideEast: Spots = (s) => [
  [right(s), level(s, 0.5)],
  [right(s), level(s, 0.75)],
  [right(s), level(s, 0.25)],
  [centered(s), below(s)],
  [centered(s), above(s)],
  [left(s), level(s, 0.75)],
];
/** 対面: 手牌の列の上、左（ドラ表示より右）、右、下、画面の右上、ドラ表示の右。 */
const aroundNorth: Spots = (s) => [
  [centered(s), above(s)],
  [Math.max(s.dora.x + s.dora.w + 8, s.row.x - s.tag.w - 24), level(s, 0.5)],
  [s.row.x + s.row.w + 32, level(s, 0.5)],
  [s.width / 2 - s.tag.w / 2, below(s)],
  [s.width - s.tag.w - 8, 8],
  [s.dora.x + s.dora.w + 8, 8],
];
/** 自家: 手前の手牌のすぐ下の、左の端・その右・真ん中。 */
const underRow: Spots = (s) => [
  [s.row.x, s.row.y + s.row.h + 4],
  [s.row.x + s.tag.w + 24, s.row.y + s.row.h + 4],
  [s.width / 2 - s.tag.w / 2, s.row.y + s.row.h + 4],
];
/** 画面の左上の、ドラ表示の下。卓が狭く、手牌の列の左に名札の入る幅が無い形で使う。 */
const underDora: Spots = (s) => [[8, s.dora.y + s.dora.h + 8]];
/** 画面の右上の、もしもの欄が開く場所の下。卓が狭く、手牌の列の右に名札の入る幅が無い形で使う。 */
const underPanel: Spots = (s) => [
  [s.width - s.tag.w - 8, s.dora.y + s.dora.h + 8],
];
/** 手前の手牌の下にある操作バーの右と左。 */
const besideBar: Spots = (s) => [
  [
    s.playback.x + s.playback.w + 16,
    s.playback.y + s.playback.h / 2 - s.tag.h / 2,
  ],
  [s.playback.x - s.tag.w - 16, s.playback.y + s.playback.h / 2 - s.tag.h / 2],
];
/** 手前の手牌の左の端に合わせた、画面の下の端。 */
const bottomEdge: Spots = (s) => [[s.row.x, s.height - s.tag.h - 8]];

/** PC の画面では名前を省略せず、高さだけを部品の縮尺に合わせる。 */
const desktopSize = (_seat: SeatSlot, scale: number): TagBox => ({
  width: null,
  height: 26 * scale,
  edge: 6,
});

const fixedSize =
  (boxes: Readonly<Record<SeatSlot, TagBox>>) =>
  (seat: SeatSlot): TagBox =>
    boxes[seat];

export const NAME_TAGS: Readonly<Record<ScreenForm, NameTagRules>> = {
  sidebar: {
    size: desktopSize,
    spots: {
      south: inOrder(bottomEdge, underRow),
      north: aroundNorth,
      west: inOrder(underDora, besideWest),
      east: inOrder(underPanel, besideEast),
    },
    anchored: true,
    overlapsOwnRow: true,
    reservesPanel: true,
    candidatesTop: null,
  },
  modern: {
    size: desktopSize,
    spots: {
      south: inOrder(besideBar, underRow),
      north: aroundNorth,
      west: besideWest,
      east: besideEast,
    },
    anchored: true,
    overlapsOwnRow: false,
    reservesPanel: true,
    // 上家の名札より下に置く。画面の高さの 35% より上には出さない。
    candidatesTop: ({ height, tagBottom, scale }) =>
      Math.max(height * 0.35, tagBottom + 12 * scale),
  },
  landscape: {
    size: fixedSize({
      south: { width: 108, height: 18, edge: 6 },
      north: { width: 90, height: 20, edge: 6 },
      west: { width: 108, height: 20, edge: 6 },
      east: { width: 108, height: 20, edge: 6 },
    }),
    spots: {
      south: underRow,
      north: aroundNorth,
      west: inOrder(underDora, besideWest),
      east: besideEast,
    },
    anchored: false,
    overlapsOwnRow: false,
    reservesPanel: true,
    // 上家の名札より下に置く。手牌の上に十分な高さが無いときも、見出しが画面の上で切れないようにする。
    candidatesTop: ({ tagBottom, handTop, candidatesHeight }) =>
      Math.max(4, Math.min(tagBottom + 6, handTop - candidatesHeight - 8)),
  },
  portrait: {
    // 上家と下家の名札は縦書きで、画面の左右の端に沿わせる。
    size: fixedSize({
      south: { width: 100, height: 20, edge: 6 },
      north: { width: 80, height: 20, edge: 6 },
      west: { width: 12, height: 92, edge: 2 },
      east: { width: 12, height: 92, edge: 2 },
    }),
    spots: {
      south: underRow,
      north: (s) => [
        [s.playback.x + 4, s.playback.y + 52],
        [8, s.row.y - 24],
        [s.width - s.tag.w - 8, s.row.y - 24],
      ],
      west: (s) => [[2, level(s, 0.5)]],
      east: (s) => [[s.width - 14, level(s, 0.5)]],
    },
    anchored: false,
    overlapsOwnRow: false,
    reservesPanel: false,
    candidatesTop: null,
  },
};
