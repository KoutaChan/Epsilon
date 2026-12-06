import type { TableStyle } from "../../../device/tableStyle.ts";

/** 卓の牌の並べ方を決める配置。PC・横に持った電話・縦に持った電話。.em-device の data-layout に書く。 */
export type Layout = "desktop" | "landscape" | "portrait";

/**
 * 画面の形。PC の配置は、卓の見せ方で 2 つに分かれる。
 *
 * - sidebar: PC。卓の右の欄に、AI の候補・解析の指標・再生の操作を並べる。
 * - modern: PC。卓を画面いっぱいに映し、AI の候補を卓の左に重ね、操作バーを手前の手牌の下に置く。
 * - landscape: 横に持った電話。AI の候補を卓の左に重ね、操作バーを卓と手前の手牌の間に置く。
 * - portrait: 縦に持った電話。卓の下に、AI の候補か直近の行動の一覧を並べる。
 */
export type ScreenForm = TableStyle | "landscape" | "portrait";

/** 画面の大きさ（CSS の px）。 */
export interface Viewport {
  readonly width: number;
  readonly height: number;
}

/** 形ごとの配置。 */
export const LAYOUT_OF: Readonly<Record<ScreenForm, Layout>> = {
  sidebar: "desktop",
  modern: "desktop",
  landscape: "landscape",
  portrait: "portrait",
};

/** AI の候補と解析の内容を出す所。table は卓の左に重ねる候補欄、side は卓の右の欄、below は卓の下の一覧。 */
export type ReviewPlace = "table" | "side" | "below";

/**
 * 形ごとの、解析の内容を出す所。再生の操作は、side では同じ欄に、ほかでは卓に重ねる操作バーに置く。もしもの操作と
 * 編集の欄は、below では同じ一覧に、ほかでは卓の上に置く。
 */
export const REVIEW_PLACE: Readonly<Record<ScreenForm, ReviewPlace>> = {
  sidebar: "side",
  modern: "table",
  landscape: "table",
  portrait: "below",
};

/** PC の画面の部品の大きさの基準にする画面の幅（px）。部品は、画面の幅とこの幅の比で拡大・縮小する。 */
export const DESKTOP_REFERENCE_WIDTH = 1440;
/** Modern の候補欄を縮め始める画面の高さ（px）。 */
export const DESKTOP_CANDIDATE_REFERENCE_HEIGHT = 760;

/**
 * 画面の大きさと卓の見せ方から、画面の形を決める。幅 680px 以下で縦長なら縦、高さ 540px 以下で横長なら横、
 * それ以外は PC で、PC の形は卓の見せ方と同じ。
 */
export function screenForm(
  { width, height }: Viewport,
  style: TableStyle,
): ScreenForm {
  if (width <= 680 && height > width) return "portrait";
  if (height <= 540 && width > height) return "landscape";
  return style;
}

/** PC の画面の部品の縮尺（画面の幅 / 1440）。 */
export function uiScale(viewport: Viewport): number {
  return viewport.width / DESKTOP_REFERENCE_WIDTH;
}

/** Modern の候補欄の縮尺。幅と高さのうち、基準との比の小さい方に合わせる。横長で高さの低い画面では、高さに合わせて縮む。 */
export function candidateScale({ width, height }: Viewport): number {
  return Math.min(
    width / DESKTOP_REFERENCE_WIDTH,
    height / DESKTOP_CANDIDATE_REFERENCE_HEIGHT,
  );
}
