import type { CSSProperties } from "react";
import {
  barForm,
  isPanel,
  isSmall,
  REVIEW_PLACE,
  sidebarWidth,
  uiScale,
  type BarForm,
  type ScreenForm,
  type Viewport,
} from "./screenForm.ts";
import type { Screen } from "./useScreen.ts";

/** 形ごとの、ドラ表示の牌の幅（px）と、ドラ表示を枠の端から離す長さ（部品の縮尺が 1 のときの px）。 */
const HUD: Readonly<
  Record<ScreenForm, { tile(frame: Viewport): number; inset: number }>
> = {
  sidebar: {
    // 小さい枠では、卓が欄の左の残りを埋めて左上の空きが狭いので、卓の幅の 1/28 にする。
    tile: (frame) =>
      Math.round(
        isSmall(frame, "sidebar")
          ? (frame.width - sidebarWidth(frame)) / 28
          : frame.width / 30,
      ),
    inset: 12,
  },
  modern: { tile: ({ width }) => Math.round(width / 30), inset: 12 },
  portraitSidebar: { tile: () => 23, inset: 10 },
  portrait: { tile: () => 23, inset: 10 },
};

/**
 * ドラ表示の牌の厚み・影・角の丸みと、牌の間・余白を決めた牌の幅（px）。牌がこれより小さい形では、それらを牌の幅に
 * 比例して小さくし、小さい牌でも同じ形に見せる。
 */
export const DORA_REFERENCE_TILE = 46;
/** 縮尺が 1 のときの、ドラ表示の牌 5 枚の外の幅（牌の間 4 つと左右の余白）。dora.css の値の和。 */
export const DORA_SPACING = 22;

/** .em-device に書く、枠の大きさで決まる属性。 */
export interface ScreenAttributes {
  /** 横長の形で、部品の縮尺が下限になる枠より小さい枠か。 */
  readonly "data-small": true | undefined;
  /** Modern の操作バーの形。操作バーを卓に重ねない形では付けない。 */
  readonly "data-bar": BarForm | undefined;
  /** 解析の欄を置く所（side は卓の右、below は卓の下）。欄の無い形では付けない。 */
  readonly "data-panel": "side" | "below" | undefined;
}

export function screenAttributes({ form, frame }: Screen): ScreenAttributes {
  return {
    "data-small": isSmall(frame, form) || undefined,
    "data-bar": form === "modern" ? barForm(frame) : undefined,
    "data-panel": isPanel(REVIEW_PLACE[form]) ? REVIEW_PLACE[form] : undefined,
  };
}

/**
 * .em-device に書く位置・大きさと CSS 変数。.em-device を卓と部品を並べる枠に重ね、横長の画面の部品の縮尺、
 * Sidebar の欄の幅、ドラ表示とツモ牌のラベルの大きさ・位置を、枠の大きさと形から決める。--em-dora-unit は、ドラ表示の
 * 牌の厚み・影・丸みと間隔に掛ける縮尺（牌の幅 / 46、1 まで）。Sidebar では、右の欄を画面の
 * 右の端に付け、枠の右に余る幅は卓と欄の間に空ける。
 */
export function screenVariables({ form, frame }: Screen): CSSProperties {
  const hud = HUD[form],
    tile = hud.tile(frame),
    dora = Math.min(1, tile / DORA_REFERENCE_TILE),
    scale = uiScale(frame, form),
    gap = form === "sidebar" ? frame.right : 0;
  return {
    left: frame.left,
    top: frame.top,
    width: frame.width + gap,
    height: frame.height,
    "--em-frame-left": `${frame.left}px`,
    "--em-frame-right": `${frame.right - gap}px`,
    "--em-frame-top": `${frame.top}px`,
    "--em-frame-gap": `${gap}px`,
    "--em-pc-ui-scale": String(scale),
    ...(form === "sidebar" && { "--em-sidebar": `${sidebarWidth(frame)}px` }),
    "--em-dora-tile": `${tile}px`,
    "--em-dora-unit": String(dora),
    "--em-dora-width": `${tile * 5 + DORA_SPACING * dora}px`,
    "--em-hud-inset": `${hud.inset * scale}px`,
  } as CSSProperties;
}
