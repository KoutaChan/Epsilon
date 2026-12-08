import type { ScreenForm } from "../../screen/screenForm.ts";
import type { ScreenRect } from "./projection.ts";
import type { SeatSlot } from "./types.ts";

/** 名札の大きさ（px）。 */
export interface TagBox {
  /** 幅。null の名札は、名前を省略せずに中身の幅に合わせる。 */
  readonly width: number | null;
  readonly height: number;
  /** 画面の左右の端との間の下限。 */
  readonly edge: number;
  /**
   * 立直した席の名札の上に出る「リーチ」の文字の高さ。名札は局面ごとに動かさないので、立直していないときも、この高さを
   * 足した矩形でほかの物と重ならない所に置く。「リーチ」を名札の左に出す名札では 0。
   */
  readonly riichi: number;
  /**
   * 「リーチ」の文字を名札の上でなく左に出すか。出す名札は、立直していないときも、名札の左に文字の幅（描いた文字で
   * 測る）を空けた矩形で置く。
   */
  readonly beside: boolean;
}

/**
 * 「リーチ」の文字を名札の左に出す席（対面と自家）。卓の上と手牌の下に文字の高さを空けないため。nameTags.css の
 * 「リーチ」の置き方と同じ席。
 */
export const RIICHI_BESIDE: ReadonlySet<SeatSlot> = new Set(["north", "south"]);

/** 候補欄の上端を決めるときに見るもの（px）。 */
export interface CandidateSite {
  /** 卓の高さ。 */
  readonly height: number;
  /** 欄を下ろせる下の端。自家の名札が欄の下にある形では、その名札の上の「リーチ」の文字の上端。 */
  readonly bottom: number;
  /** 上家（画面の左の席）の名札の下端。 */
  readonly tagBottom: number;
  /** 候補欄の高さ。 */
  readonly candidatesHeight: number;
  /** 部品と間隔の縮尺。 */
  readonly scale: number;
}

/**
 * 卓の左に重ねる候補欄の上端と、3 番目の候補を外すか（tight）。上位に入らなかった実際の選択まで並べた欄が、欄の
 * 決まった場所（欄の高さによらない所）から卓の下の端までに収まらないときだけ、3 番目の候補を外して、実際の選択を
 * その場所に出す。
 *
 * @param candidatesTop 欄の上端を決める、形ごとの決まり
 * @param heightOf 3 番目の候補を外した（true）・外さない（false）欄の高さ（px）を測る
 * @param yielding 実際の選択に場所を譲れる 3 番目の候補があるか
 */
export function fitCandidates(
  candidatesTop: (site: CandidateSite) => number,
  site: Omit<CandidateSite, "candidatesHeight">,
  heightOf: (tight: boolean) => number,
  yielding: boolean,
): { readonly top: number; readonly tight: boolean } {
  const topOf = (candidatesHeight: number) =>
    candidatesTop({ ...site, candidatesHeight });
  const full = topOf(heightOf(false));
  const tight = yielding && full < topOf(0);
  return { top: tight ? topOf(heightOf(true)) : full, tight };
}

/**
 * 名札を置く候補から 1 つ選ぶ。空いている候補があれば、そのうちの先の物。無ければ、ほかの物と重なる面積がいちばん
 * 小さい候補（同じなら先の物）。
 *
 * @param clear 候補が空いているか
 * @param covered 候補がほかの物と重なる面積
 */
export function chooseSpot<T>(
  candidates: readonly T[],
  clear: (spot: T) => boolean,
  covered: (spot: T) => number,
): T {
  return (
    candidates.find(clear) ??
    candidates.reduce((best, spot) =>
      covered(spot) < covered(best) ? spot : best,
    )
  );
}

/**
 * 名札を手牌の列の外側の辺に沿ってずらし、空いている所を選ぶ。決まった所（ずらし 0）から、ずらしの小さい順に、列の
 * 持ち主から見て右・左の交互に step ずつ、limit まで試す。空いている所が無ければ、ほかの物と重なる面積がいちばん
 * 小さい所。
 *
 * @param place 列の持ち主から見て右へ offset（px、負なら左へ）ずらした名札の矩形
 * @param clear 名札が空いているか
 * @param covered 名札がほかの物と重なる面積
 */
export function slideAlongEdge(
  place: (offset: number) => ScreenRect,
  clear: (tag: ScreenRect) => boolean,
  covered: (tag: ScreenRect) => number,
  step: number,
  limit: number,
): ScreenRect {
  const offsets = [0];
  for (let offset = step; offset <= limit; offset += step)
    offsets.push(offset, -offset);
  return chooseSpot(offsets.map(place), clear, covered);
}

/** 画面の形ごとの、名札の大きさと手牌の列との間。 */
export interface NameTagRules {
  /**
   * 名札の大きさ。
   *
   * @param scale 部品と間隔の縮尺
   */
  size(seat: SeatSlot, scale: number): TagBox;
  /** 手牌の列の外の端と、名札とその上の「リーチ」の文字を合わせた矩形の間（部品の縮尺が 1 のときの px）。 */
  readonly gap: number;
  /** もしもの欄が開く場所（卓の右上の、ドラ表示と左右対称の所）を、閉じている間も空けておくか。 */
  readonly reservesPanel: boolean;
  /** 卓の左に重ねる候補欄の上端。候補欄を卓に重ねない形は null。 */
  readonly candidatesTop: ((site: CandidateSite) => number) | null;
}

/** 名札と、ほかの物の間に少なくとも空ける長さ（部品の縮尺が 1 のときの px）。 */
export const TAG_CLEARANCE = 2;
/** 名札と画面の上下の端の間に少なくとも空ける長さ（部品の縮尺が 1 のときの px）。 */
export const TAG_EDGE = 4;
/** 横長の形の、手牌の列の外の端と名札の間（部品の縮尺が 1 のときの px）。 */
const ROW_GAP = 8;

/** 横長の形の名札の高さと、その上の「リーチ」の文字の高さ（部品の縮尺が 1 のときの px）。 */
const DESKTOP_TAG = { height: 26, riichi: 20 } as const;
/** 横長の形では名前を省略せず、高さと端との間を部品の縮尺に合わせる。 */
const desktopSize = (seat: SeatSlot, scale: number): TagBox => ({
  width: null,
  height: DESKTOP_TAG.height * scale,
  edge: 6 * scale,
  riichi: RIICHI_BESIDE.has(seat) ? 0 : DESKTOP_TAG.riichi * scale,
  beside: RIICHI_BESIDE.has(seat),
});

/**
 * 横長の形で、手前の手牌の下と対面の列の上に名札を置くのに要る高さ（部品の縮尺が 1 のときの px）。列との間、名札、
 * 画面の端との間を足す。この 2 つの名札の「リーチ」の文字は名札の左に出すので、高さに入れない。
 */
export const TAG_ROOM = ROW_GAP + DESKTOP_TAG.height + TAG_EDGE;

const fixedSize =
  (boxes: Readonly<Record<SeatSlot, TagBox>>) =>
  (seat: SeatSlot): TagBox =>
    boxes[seat];

/**
 * 縦の 2 つの形に共通の名札。上家と下家の名札は縦書きにし、列と画面の端の狭い間に入れる。縦書きの名札の上は空けない。
 */
const PORTRAIT = {
  size: fixedSize({
    south: { width: 100, height: 20, edge: 6, riichi: 0, beside: true },
    north: { width: 80, height: 20, edge: 6, riichi: 0, beside: true },
    west: { width: 12, height: 92, edge: 2, riichi: 0, beside: false },
    east: { width: 12, height: 92, edge: 2, riichi: 0, beside: false },
  }),
  gap: 4,
  reservesPanel: false,
  candidatesTop: null,
} as const satisfies NameTagRules;

/**
 * 名札は、どの形でも、その席の手牌の列の外側（卓のふちの側）に置く。他家は副露の無い列を置くいつもの所の真ん中に
 * 揃え、対面は列の上の真ん中、上家は列の左の真ん中、下家は列の右の真ん中。自家は手牌の下の、最初の牌の左の端に
 * 揃える。ドラ表示などに当たるときだけ、同じ辺に沿ってずらす。
 */
export const NAME_TAGS: Readonly<Record<ScreenForm, NameTagRules>> = {
  sidebar: {
    size: desktopSize,
    gap: ROW_GAP,
    reservesPanel: true,
    candidatesTop: null,
  },
  modern: {
    size: desktopSize,
    gap: ROW_GAP,
    reservesPanel: true,
    // 上家の名札より下に置く。画面の高さの 35% より上には出さない。その下に候補欄が収まらない低い画面では、
    // 下ろせる下の端に収まる所まで上げる。
    candidatesTop: ({ height, bottom, tagBottom, candidatesHeight, scale }) =>
      Math.min(
        Math.max(height * 0.35, tagBottom + 12 * scale),
        bottom - candidatesHeight - 8 * scale,
      ),
  },
  portraitSidebar: PORTRAIT,
  portrait: PORTRAIT,
};
