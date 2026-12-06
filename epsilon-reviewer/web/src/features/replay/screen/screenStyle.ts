import type { CSSProperties } from "react";
import {
  candidateScale,
  LAYOUT_OF,
  uiScale,
  type Layout,
  type Viewport,
} from "./screenForm.ts";
import type { Screen } from "./useScreen.ts";

/** 配置ごとの、ドラ表示の牌の幅と、ドラ表示を画面の端から離す長さ（px）。 */
const HUD: Readonly<
  Record<Layout, { tile(viewport: Viewport): number; inset: number }>
> = {
  desktop: { tile: ({ width }) => Math.round(width / 30), inset: 16 },
  landscape: { tile: () => 24, inset: 16 },
  portrait: { tile: () => 23, inset: 10 },
};

/** .em-device に書く CSS 変数。PC の画面の部品の縮尺と、ドラ表示の大きさ・位置を、画面の大きさと形から決める。 */
export function screenVariables({ viewport, form }: Screen): CSSProperties {
  const hud = HUD[LAYOUT_OF[form]],
    tile = hud.tile(viewport);
  return {
    "--em-pc-ui-scale": String(uiScale(viewport)),
    "--em-pc-candidate-scale": String(candidateScale(viewport)),
    "--em-dora-tile": `${tile}px`,
    "--em-dora-width": `${tile * 5 + 22}px`,
    "--em-hud-inset": `${hud.inset}px`,
  } as CSSProperties;
}
