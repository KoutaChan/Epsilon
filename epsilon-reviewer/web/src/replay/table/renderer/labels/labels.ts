import type { SeatSlot } from "../../../document/seats.ts";
import {
  isOnTable,
  LAYOUT_OF,
  REVIEW_PLACE,
  SCENARIO_PANEL,
  SMALL_SCENARIO_PANEL,
  type ScenarioPlace,
  type ScreenForm,
} from "../../../layout/screenForm.ts";
import type { Composition } from "../camera/composition.ts";
import {
  elementRect,
  type Bleed,
  type ScreenRect,
  type View,
} from "../camera/view.ts";
import { DIMENSIONS } from "../geometry/dimensions.ts";
import type { TableFrame, TableHost } from "../types.ts";
import { tileAreas } from "./areas.ts";
import { placeCandidates } from "./candidates.ts";
import {
  RIICHI_ABOVE,
  TAG_CLEARANCE,
  TAG_EDGE,
  TAG_RULES,
  type TagRule,
} from "./rules.ts";
import { settle, type TagRoom } from "./settle.ts";
import { tagTrack } from "./tracks.ts";

/** 名札を置く順。見ている席の名札を先に置き、ほかの席の名札はその残りから選ぶ。 */
const PLACEMENT_ORDER = ["south", "north", "west", "east"] as const;
/** 名札を留める端。名前の長さで幅が変わっても、列に揃える側の端は動かない。 */
const ANCHOR: Readonly<Record<SeatSlot, "left" | "right">> = {
  south: "left",
  north: "right",
  west: "right",
  east: "left",
};
/** 名札を切っても残す、名前の文字の数。 */
const KEPT_LETTERS = 3;
/** 名札が画面の端に触れているかを見るときの誤差（px）。 */
const EDGE_TOLERANCE = 0.5;

const nameOf = (tag: HTMLElement) =>
  tag.querySelector<HTMLElement>(".em-player-name");
const riichiOf = (tag: HTMLElement) =>
  tag.querySelector<HTMLElement>(".em-player-riichi");

/** 名札の、名前を切ったときの幅。名前が今切られていても、同じ幅になる。 */
function shortestWidth(tag: HTMLElement, { width }: TagRule): number {
  if (width !== null) return width;
  const name = nameOf(tag);
  if (!name) return tag.offsetWidth;
  const letters = KEPT_LETTERS * parseFloat(getComputedStyle(name).fontSize);
  return (
    tag.offsetWidth - name.offsetWidth + Math.min(name.scrollWidth, letters)
  );
}

/** 名札の左に出す「リーチ」の文字の幅と、名札との間。立直していないときも、見えない文字で測る。 */
function riichiBeside(tag: HTMLElement, { riichi }: TagRule): number {
  const text = riichiOf(tag);
  return riichi === "beside" && text
    ? text.offsetWidth + parseFloat(getComputedStyle(text).marginRight)
    : 0;
}

/** もしもの欄を卓の右上に開く場所。ドラ表示と左右対称の所に、ドラ表示より小さくならない欄を開く。 */
function scenarioArea(
  place: ScenarioPlace,
  hud: ScreenRect,
  width: number,
  { left, right }: Bleed,
  uiScale: number,
): ScreenRect {
  const small = place === "tableSmall",
    w = Math.max(
      hud.w,
      small ? SMALL_SCENARIO_PANEL.minWidth : SCENARIO_PANEL.minWidth,
    ),
    scale = small
      ? SMALL_SCENARIO_PANEL.scale
      : Math.max(SCENARIO_PANEL.minimumScale, uiScale);
  return {
    x: width + right - (hud.x + left) - w,
    y: hud.y,
    w,
    h: Math.max(hud.h, SCENARIO_PANEL.height * scale),
  };
}

export interface Labels {
  /** 上家と下家の名札が、列の外の端から要る幅（px）。左右の列の外に名札を収めない、縦の形では 0。 */
  sideRoom(form: ScreenForm, uiScale: number): number;
  /** 名札を置き、卓の左に重ねる候補欄の上の端を決める。名札は、画面か名札の幅が変わったときだけ置き直す。 */
  update(table: View, composition: Composition, frame: TableFrame): void;
}

export function createLabels(host: TableHost): Labels {
  const { playerLabels } = host;
  let placed: { composition: Composition; key: string } | null = null;

  function placeTags(
    table: View,
    composition: Composition,
    { form, uiScale, scenarioPlace, bleed }: TableFrame,
  ) {
    const { gap, tags } = TAG_RULES[LAYOUT_OF[form]],
      dimensions = DIMENSIONS[LAYOUT_OF[form]],
      seated = PLACEMENT_ORDER.filter((slot) => !playerLabels[slot].hidden),
      blocked = tileAreas(table, composition, dimensions, seated),
      { hud } = composition;
    if (hud) {
      blocked.push(hud);
      if (isOnTable(scenarioPlace))
        blocked.push(
          scenarioArea(scenarioPlace, hud, table.width, bleed, uiScale),
        );
    }
    for (const control of host.controls)
      blocked.push(elementRect(host.board, control));
    for (const slot of seated) {
      const tag = playerLabels[slot],
        rule = tags[slot],
        height = rule.height * uiScale;
      tag.style.width = "";
      tag.style.height = height + "px";
      const natural = rule.width ?? tag.offsetWidth,
        minimum = shortestWidth(tag, rule),
        above = rule.riichi === "above" ? RIICHI_ABOVE * uiScale : 0,
        beside = riichiBeside(tag, rule),
        bounds = {
          left: rule.edge * uiScale - bleed.left,
          right: table.width + bleed.right - rule.edge * uiScale,
        },
        edge = TAG_EDGE * uiScale;
      const room: TagRoom = {
        inside: {
          x: bounds.left - EDGE_TOLERANCE,
          y: edge - EDGE_TOLERANCE,
          w: bounds.right - bounds.left + 2 * EDGE_TOLERANCE,
          h: table.height - 2 * edge + 2 * EDGE_TOLERANCE,
        },
        blocked,
        clearance: TAG_CLEARANCE * uiScale,
      };
      const whole = ({ x, y, w, h }: ScreenRect): ScreenRect => ({
        x: x - beside,
        y: y - above,
        w: w + beside,
        h: h + above,
      });
      const settled = (width: number) =>
        settle(
          tagTrack(
            slot,
            { width, minimum, height, above },
            gap * uiScale,
            bounds,
            table,
            composition,
            dimensions.opponents,
          ),
          whole,
          room,
          uiScale,
          Math.max(table.width, table.height),
        );
      // 元の幅の名札が辺のどこにも空いていなければ、名前を切った幅で探し直す。
      const full = settled(natural),
        { spot } = full.clear || minimum >= natural ? full : settled(minimum);
      if (rule.width !== null || spot.w < natural)
        tag.style.width = spot.w + "px";
      const right = ANCHOR[slot] === "right";
      tag.style.left = right ? "auto" : spot.x + "px";
      tag.style.right = right ? table.width - spot.x - spot.w + "px" : "auto";
      tag.style.top = spot.y + "px";
      blocked.push(whole(spot));
    }
  }

  return {
    sideRoom(form, uiScale) {
      const layout = LAYOUT_OF[form];
      if (layout !== "desktop") return 0;
      const { gap, tags } = TAG_RULES[layout];
      return Math.max(
        ...(["west", "east"] as const).map((slot) =>
          playerLabels[slot].hidden
            ? 0
            : shortestWidth(playerLabels[slot], tags[slot]) +
              (gap + tags[slot].edge) * uiScale,
        ),
      );
    },
    update(table, composition, frame) {
      // 名前と「リーチ」の文字の幅は、字の読み込みで変わる。
      const key = [
        frame.scenarioPlace,
        ...Object.values(playerLabels).map(
          (tag) =>
            `${tag.hidden}:${nameOf(tag)?.textContent}:${nameOf(tag)?.scrollWidth}:${riichiOf(tag)?.offsetWidth}`,
        ),
      ].join("|");
      if (placed?.composition !== composition || placed.key !== key) {
        placed = { composition, key };
        placeTags(table, composition, frame);
      }
      if (REVIEW_PLACE[frame.form] === "table")
        placeCandidates(host, table.height, frame.uiScale);
    },
  };
}
