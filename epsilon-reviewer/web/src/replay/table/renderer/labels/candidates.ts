import { elementRect } from "../camera/view.ts";
import type { TableHost } from "../types.ts";

/** 候補欄の上の端の、卓の高さに対する割合の下限。 */
const TOP_SHARE = 0.35;
/** 候補欄と、上家の名札の間と、下の物の間（部品の縮尺が 1 のときの px）。 */
const BELOW_TAG = 12;
const ABOVE_BOTTOM = 8;

/**
 * 卓の左に重ねる候補欄を、上家の名札より下で、画面の高さの 35% より上に出ない所に置く。その下に欄が収まらない低い
 * 画面では、収まる所まで上げる。
 *
 * 上位に入らなかった実際の選択まで並べた欄が決まった所に収まらないときは、欄に data-tight を付けて 3 番目の候補を
 * 外し、実際の選択をその場所に出す。
 *
 * @param height 卓の枠の高さ（px）
 */
export function placeCandidates(
  { board, device, playerLabels, candidates }: TableHost,
  height: number,
  uiScale: number,
): void {
  const column = candidates();
  if (!column) return;
  const west = elementRect(board, playerLabels.west),
    { x, w } = elementRect(board, column),
    // 自家の名札と、その左の「リーチ」の文字。欄の幅の下にあれば、欄をその上までに収める。
    own = playerLabels.south.hidden
      ? []
      : [
          playerLabels.south,
          ...playerLabels.south.querySelectorAll(".em-player-riichi"),
        ].map((element) => elementRect(board, element)),
    under =
      own.some((box) => box.x < x + w) && own.some((box) => box.x + box.w > x),
    bottom = under ? Math.min(...own.map((box) => box.y)) : height,
    preferred = Math.max(
      height * TOP_SHARE,
      west.y + west.h + BELOW_TAG * uiScale,
    );
  const topOf = (tight: boolean) => {
    column.toggleAttribute("data-tight", tight);
    return Math.min(
      preferred,
      bottom - column.offsetHeight - ABOVE_BOTTOM * uiScale,
    );
  };
  let top = topOf(false);
  if (column.querySelector(".is-yielding") && top < preferred)
    top = topOf(true);
  device.style.setProperty("--em-action-candidates-top", top + "px");
}
