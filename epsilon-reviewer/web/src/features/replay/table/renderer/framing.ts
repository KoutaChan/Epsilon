import { candidateScale, type ScreenForm } from "../../screen/screenForm.ts";

/**
 * 画面の形ごとの、卓と手前の手牌の収め方。composition は、この表の数だけで形の違いを決める。
 * 長さは CSS の px、角度は度。
 */
export interface Framing {
  /** 卓を映すカメラの仰角。 */
  readonly elevation: number;
  /** 卓を映すカメラの縦の画角。 */
  readonly fov: number;
  /** 画面の上に空ける高さ。 */
  readonly top: number;
  /** 画面の下に空ける高さ。縦の画面では、卓の下の一覧の高さを含む。 */
  readonly bottom: number;
  /**
   * 卓と手前の手牌の間。
   *
   * @param width 卓の幅
   * @param bar 操作バーの高さ
   */
  gap(width: number, bar: number): number;
  /** 手前の手牌の列に使える幅。 */
  handWidth(width: number): number;
  /** 卓の左右それぞれに空ける幅。 */
  side(width: number, height: number): number;
  /** 余った高さのうち、卓の上と、卓と手前の手牌の間に配る割合。残りは手牌の下に残る。 */
  readonly spare: { readonly table: number; readonly hand: number };
  /** 操作バーの置き方。 */
  readonly bar: {
    /** 操作バーを何の下に置くか。 */
    readonly below: "table" | "hand";
    /** その物と操作バーの間。 */
    readonly gap: number;
    /** 操作バーの高さを、卓と手牌を収める高さから引くか。手牌の下に操作バーを重ねずに置く形で true にする。 */
    readonly reserved: boolean;
  };
  /**
   * 卓の左に重ねる候補欄の列。卓を真ん中から左へ寄せても、上家の牌がこの列に入らないようにする。列を取らない形は null。
   */
  readonly column: {
    /** 列の幅。 */
    readonly width: number;
    /** 卓を左へ寄せる長さの上限。 */
    readonly shift: number;
    /** 卓の右の端と画面の右の端の間の下限。 */
    readonly right: number;
  } | null;
  /** ドラ表示を卓の上の端よりどれだけ上に置くか。画面の上の端から 16px に固定する形は null。 */
  readonly hudAboveTable: number | null;
  /** 卓の枠を描くか。 */
  readonly framed: boolean;
  /** 卓面の布の拡大率（x・y）。null なら、牌の列の幅に合わせた卓の広げ方に従う。 */
  readonly felt: readonly [number, number] | null;
  /** 布の模様を繰り返す回数（x・y）。 */
  readonly weave: readonly [number, number];
  /** 画面の下の左右の角まで卓面が届くように、卓を広げるか。卓の手前の枠は画面の下に隠れる。 */
  readonly fill: boolean;
}

/** ドラ表示を画面の上の端から離す長さ（px）。 */
export const HUD_TOP = 16;
/** Modern で、基準の大きさの候補欄の右端（desktop.css の left と width の和、px）。 */
export const DESKTOP_CANDIDATES_RIGHT = 204;

/** PC の 2 つの形に共通の収め方。対面の名札を手牌の横に置き、卓を画面の上の端まで寄せる。 */
const DESKTOP = {
  elevation: 48,
  fov: 50,
  top: 16,
  bottom: 16,
  gap: () => 12,
  handWidth: (width: number) => width - width * 0.1,
  spare: { table: 0.5, hand: 0.5 },
  column: null,
  hudAboveTable: null,
  framed: true,
  felt: null,
  weave: [3, 3],
  fill: true,
} as const satisfies Partial<Framing>;

export const FRAMINGS: Readonly<Record<ScreenForm, Framing>> = {
  sidebar: {
    ...DESKTOP,
    side: () => 0,
    bar: { below: "hand", gap: 0, reserved: false },
  },
  modern: {
    ...DESKTOP,
    // 上家の牌を候補欄に入れず、右も同じだけ空けて卓を真ん中に置く。
    side: (width, height) =>
      DESKTOP_CANDIDATES_RIGHT * candidateScale({ width, height }) + 16,
    bar: { below: "hand", gap: 10, reserved: true },
  },
  landscape: {
    elevation: 44,
    fov: 28,
    top: 28,
    bottom: 26,
    // 卓と手牌の間に操作バーを置く。
    gap: (_width, bar) => bar + 12,
    handWidth: (width) => width - 24,
    side: () => 0,
    spare: { table: 0, hand: 0 },
    bar: { below: "table", gap: 4, reserved: false },
    column: { width: 156, shift: 6, right: 8 },
    hudAboveTable: null,
    framed: true,
    felt: null,
    weave: [3, 3],
    fill: false,
  },
  portrait: {
    elevation: 68,
    fov: 55,
    top: 98,
    bottom: 300,
    gap: (width) => 21 + Math.max(8, Math.min(14, width * 0.025)),
    handWidth: (width) => width - 24,
    side: () => 0,
    spare: { table: 0.5, hand: 0 },
    bar: { below: "table", gap: 4, reserved: false },
    column: null,
    hudAboveTable: 88,
    framed: false,
    felt: [4, 6],
    weave: [12, 18],
    fill: false,
  },
};
