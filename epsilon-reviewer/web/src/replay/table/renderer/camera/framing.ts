import type { TableStyle } from "../../../../settings/settings.ts";
import {
  OVERLAY_SIDE,
  type Layout,
  type Screen,
} from "../../../layout/screen.ts";
import { TAG_ROOM } from "../labels/rules.ts";

/**
 * 画面の形ごとの、卓と手前の手牌の収め方。composition は、この表の値だけで形の違いを決める。長さは部品の縮尺が 1 の
 * ときの px で、幅を受け取る関数にも、縮尺で割った幅を渡す。角度は度。
 */
export interface Framing {
  /** 卓を映すカメラの仰角と、縦の画角。 */
  readonly elevation: number;
  fov(width: number): number;
  /** 画面の上と下に空ける高さ。縦の画面の下には、卓の下の一覧の高さを含む。 */
  readonly top: number;
  readonly bottom: number;
  /** 手前の手牌の牌の下に残す高さ。自家の名札を手牌の下に置く形で、名札の入る高さにする。 */
  readonly underHand: number;
  /** 卓と手前の手牌の間。 */
  gap(width: number): number;
  /** 手前の手牌の列に使える幅。 */
  handWidth(width: number): number;
  /** 手前の手牌の列の左の端を、画面の左の端からこれより内に置く。外に出る列だけ、その分を右へずらす。 */
  readonly handInset: number;
  /** 卓が小さく映っても残す、手前の牌の幅（px。縮尺は掛けない）。 */
  readonly handMinimum: number;
  /** 卓の左右それぞれに空ける幅。 */
  readonly side: number;
  /**
   * 手前の列を上家と下家の列の線の内に収め、上家と下家の名札が列の外に入るまで卓を小さくするか。左右の列が画面の縦に
   * 長く映る、横長の形で true にする。
   */
  readonly sideRows: boolean;
  /** 余った高さのうち、卓の上に空ける割合。残りは手前の手牌の下に残る。 */
  readonly spare: number;
  /** 操作バーを何の下に、どれだけ離して置くか。reserved なら、バーの高さも画面に収める。 */
  readonly bar: {
    readonly below: "table" | "hand";
    readonly gap: number;
    readonly reserved: boolean;
  };
  /** ドラ表示を画面の上の端から離す長さ。 */
  readonly hudTop: number;
  /** ドラ表示を卓の上の端よりどれだけ上に置くか。画面の上の端から hudTop に固定する形は null。 */
  readonly hudAboveTable: number | null;
  readonly surface: Surface;
}

/** 卓の枠と布の見せ方。 */
export interface Surface {
  /** 卓の枠を描くか。 */
  readonly framed: boolean;
  /** 卓面の布の拡大率（x・y）。null なら、牌の列に合わせた卓の広げ方に従う。 */
  readonly felt: readonly [number, number] | null;
  /** 布の模様を繰り返す回数（x・y）。 */
  readonly weave: readonly [number, number];
  /** 画面の下の辺の端から端まで卓面が届くように、卓を広げるか。 */
  readonly fill: boolean;
}

/**
 * 横長の 2 つの形に共通の収め方。卓のすぐ下に手前の手牌を置き、その組を画面の下に寄せる。余った高さは卓の上に空け、
 * 少なくとも、対面の名札を列の上に置く高さは残す。
 */
const DESKTOP = {
  // 左右の列が奥へすぼみすぎない角度で見下ろす（列の奥の牌の幅が手前の 0.7 ほど）。
  elevation: 53,
  // 奥の対面の牌が手前の手牌に比べて小さく映りすぎないよう、遠近を弱める。細い卓では遠近を強めて左右の列を内側に
  // 寄せ、列の外に名札を置く余白を残す（幅 700 以下で 50°、1000 以上で 35°、その間はなめらかにつなぐ）。
  fov: (width) => 50 - 15 * Math.min(1, Math.max(0, (width - 700) / 300)),
  top: TAG_ROOM,
  bottom: 12,
  gap: () => 9,
  handMinimum: 0,
  sideRows: true,
  spare: 1,
  hudTop: 12,
  hudAboveTable: null,
} as const satisfies Partial<Framing>;

/** 縦の Sidebar で、卓の下の欄（AI の候補 2 行・解析の指標の表・再生の操作）に残す高さ（px）。 */
const PORTRAIT_PANEL_HEIGHT = 315;

/** 縦に持った電話の収め方。卓は布で画面を覆い、卓の上に再生の操作かもしもの欄の入る高さを空ける。 */
const PORTRAIT: Framing = {
  elevation: 68,
  fov: () => 55,
  top: 98,
  bottom: 300,
  underHand: 0,
  gap: (width) => 21 + Math.max(8, Math.min(14, width * 0.025)),
  handWidth: (width) => width - 24,
  handInset: 0,
  handMinimum: 40,
  side: 0,
  sideRows: false,
  spare: 0.5,
  bar: { below: "table", gap: 4, reserved: false },
  hudTop: 16,
  hudAboveTable: 88,
  surface: { framed: false, felt: [4, 6], weave: [12, 18], fill: false },
};

const FRAMINGS: Readonly<
  Record<Layout, Readonly<Record<TableStyle, Framing>>>
> = {
  desktop: {
    sidebar: {
      ...DESKTOP,
      underHand: TAG_ROOM,
      handWidth: (width) => width * 0.9,
      handInset: 0,
      side: 0,
      bar: { below: "hand", gap: 0, reserved: false },
      surface: { framed: true, felt: null, weave: [3, 3], fill: true },
    },
    overlay: {
      ...DESKTOP,
      underHand: 0,
      // 上家の牌を候補欄に入れず、右も同じだけ空けて卓を真ん中に置く。手前の手牌の列は、候補欄に入るときだけ右へ
      // ずらし、画面の右の端の手前までに収める。
      side: OVERLAY_SIDE,
      handWidth: (width) => width - OVERLAY_SIDE - width * 0.05,
      handInset: OVERLAY_SIDE,
      bar: { below: "hand", gap: 7.5, reserved: true },
      // 牌の大きさが画面の高さで決まる横に長い画面で、卓が牌に比べて大きく映りすぎないよう、下の角までは広げない。
      surface: { framed: true, felt: null, weave: [3, 3], fill: false },
    },
  },
  portrait: {
    // 卓の下に、横長の画面の右の欄と同じ欄を置く。余った高さも欄に配り、卓の上はドラ表示の分だけ空ける。
    sidebar: {
      ...PORTRAIT,
      top: 72,
      bottom: PORTRAIT_PANEL_HEIGHT,
      spare: 0,
    },
    overlay: PORTRAIT,
  },
};

export function framingOf({ layout, style }: Screen): Framing {
  return FRAMINGS[layout][style];
}
