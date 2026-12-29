import type { SeatSlot } from "../../../document/seats.ts";
import type { Layout } from "../../../layout/screenForm.ts";

// 名札の決まり。長さは、部品の縮尺が 1 のときの px。
//
// 名札は、その席の手牌の列の外側（卓のふちの側）に置く。他家は副露の無い列を置くいつもの所の真ん中に揃え、対面は列の
// 上、上家は列の左、下家は列の右。自家は手牌の下の、最初の牌の左の端に揃える。ほかの物に当たるときだけ、同じ辺に
// 沿ってずらす。

/** 名札と、ほかの物の間に少なくとも空ける長さ。 */
export const TAG_CLEARANCE = 2;
/** 名札と画面の上下の端の間に少なくとも空ける長さ。 */
export const TAG_EDGE = 4;

export interface TagRule {
  /** 幅。null の名札は、中身の幅に合わせる。 */
  readonly width: number | null;
  readonly height: number;
  /** 画面の左右の端との間の下限。 */
  readonly edge: number;
  /**
   * 立直した席の「リーチ」の文字を、名札の上と左のどちらに出すか。名札は局面ごとに動かさないので、立直していない
   * ときも、文字の分を空けた所に置く。縦書きの名札の上は空けない（null）。
   */
  readonly riichi: "above" | "beside" | null;
}

/** 名札の上に出す「リーチ」の文字の高さ。 */
export const RIICHI_ABOVE = 20;

interface LayoutTags {
  /** 手牌の列の外の端と、名札とその上の「リーチ」の文字を合わせた矩形の間。 */
  readonly gap: number;
  readonly tags: Readonly<Record<SeatSlot, TagRule>>;
}

const DESKTOP_TAG = { width: null, height: 26, edge: 6 } as const;

export const TAG_RULES: Readonly<Record<Layout, LayoutTags>> = {
  // 対面と自家の名札は、卓の上と手牌の下に文字の高さを空けないよう、「リーチ」を左に出す。
  desktop: {
    gap: 8,
    tags: {
      south: { ...DESKTOP_TAG, riichi: "beside" },
      north: { ...DESKTOP_TAG, riichi: "beside" },
      west: { ...DESKTOP_TAG, riichi: "above" },
      east: { ...DESKTOP_TAG, riichi: "above" },
    },
  },
  // 上家と下家の名札は縦書きにし、列と画面の端の狭い間に入れる。
  portrait: {
    gap: 4,
    tags: {
      south: { width: 100, height: 20, edge: 6, riichi: "beside" },
      north: { width: 80, height: 20, edge: 6, riichi: "beside" },
      west: { width: 12, height: 92, edge: 2, riichi: null },
      east: { width: 12, height: 92, edge: 2, riichi: null },
    },
  },
};

/** 横長の形で、手前の手牌の下と対面の列の上に名札を置くのに要る高さ。 */
export const TAG_ROOM = TAG_RULES.desktop.gap + DESKTOP_TAG.height + TAG_EDGE;
