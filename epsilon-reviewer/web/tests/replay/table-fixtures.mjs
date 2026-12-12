import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as THREE from "three";
import {
  barForm,
  LAYOUT_OF,
  screenFrame,
  sidebarWidth,
  uiScale,
} from "../../src/features/replay/screen/screenForm.ts";
import { createComposition } from "../../src/features/replay/table/renderer/composition.ts";
import { tableDimensions } from "../../src/features/replay/table/renderer/projection.ts";
import { createResources } from "../../src/features/replay/table/renderer/resources.ts";
import {
  PLAYER_ROW_WIDTH,
  RIVER_ROW_TILES,
  RIVER_ROWS,
} from "../../src/features/replay/table/renderer/tileLayout.ts";
import { createTileLayer } from "../../src/features/replay/table/renderer/tiles.ts";
import { discard, meld } from "./fixtures.mjs";

export const SEATS = ["south", "east", "north", "west"];

export const EPSILON = 1e-9;

/**
 * 河を囲む線の内に収まる、いちばん長い河の牌の数。3 段目が 1 段の 6 枚より 4 枚長く、最後の牌が横向きの立直の宣言牌でも、
 * 河の外の端の内に収まる。
 */
export const LONG_RIVER = RIVER_ROWS * RIVER_ROW_TILES + 4;

/**
 * 牌の並べ方（desktop・portrait）と画面の見せ方から、画面の形を返す。sidebar は、AI の候補と再生の操作を卓の外の欄
 * （横長の画面では卓の右、縦の画面では卓の下）に置く Sidebar の見せ方か。
 */
export const formOf = (mode, sidebar = false) =>
  mode === "desktop"
    ? sidebar
      ? "sidebar"
      : "modern"
    : sidebar
      ? "portraitSidebar"
      : "portrait";

/** 横に持った電話の画面で、卓と部品を並べる枠の幅と高さ。PC と同じ横長の形で映す。 */
export const PHONE_LANDSCAPE = [
  [932, 430],
  [844, 390],
  [740, 360],
  [667, 375],
].map(([width, height]) => {
  const frame = screenFrame({ width, height }, "modern");
  return [frame.width, frame.height];
});

/**
 * 卓の幅・高さ、牌の並べ方、横長の画面の見せ方が Sidebar か（AI の候補と操作バーが卓の右の欄にある）。
 * Sidebar では卓が欄の左の残りに収まるので、横に持った電話の行の幅は、枠の幅から欄の幅を引いた残りにする。
 */
export const SCREEN_SIZES = [
  [1920, 1080, "desktop", false],
  [1366, 768, "desktop", false],
  [1920, 1080, "desktop", true],
  [1366, 768, "desktop", true],
  ...PHONE_LANDSCAPE.map(([width, height]) => [
    width,
    height,
    "desktop",
    false,
  ]),
  ...PHONE_LANDSCAPE.map(([width, height]) => [
    Math.round(width - sidebarWidth({ width, height })),
    height,
    "desktop",
    true,
  ]),
  [390, 844, "portrait"],
  [360, 800, "portrait"],
  [390, 844, "portrait", true],
  [360, 640, "portrait", true],
];

// 操作バーの大きさは再生の CSS の値をそのまま読む。index.css が読む順にファイルをつなぐ。

const styles = new URL("../../src/features/replay/styles/", import.meta.url);
const css = [
  ...readFileSync(new URL("index.css", styles), "utf8").matchAll(
    /@import "\.\/([^"]+)";/g,
  ),
]
  .map(([, file]) => readFileSync(new URL(file, styles), "utf8"))
  .join("\n")
  .replace(/\/\*[\s\S]*?\*\//g, "");
/** セレクターが一致する CSS のルールの宣言を集める。セレクターの空白はまとめてから比べ、同じプロパティは後のルールの値で上書きする。 */

function style(selector) {
  const result = {};
  for (const [, selectors, body] of css.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    if (selectors.replace(/\s+/g, " ").trim() !== selector) continue;
    for (const declaration of body.split(";")) {
      const colon = declaration.indexOf(":");
      if (colon > 0)
        result[declaration.slice(0, colon).trim()] = declaration
          .slice(colon + 1)
          .trim();
    }
  }
  assert.ok(Object.keys(result).length > 0, `No rule for ${selector}`);
  return result;
}

/** PC の画面と縦の Sidebar の欄に共通の、再生の操作のルール。 */
const controlRule = (part) =>
  style(
    `#epsilon-review-material .em-device:is([data-layout="desktop"], [data-panel="below"]) ${part}`,
  );
/** 縦の Modern の画面（解析の欄の無い縦の画面）だけのルール。 */
const portraitRule = (part) =>
  style(
    `#epsilon-review-material .em-device[data-layout="portrait"]:not([data-panel]) ${part}`,
  );
/** calc(Npx * var(--em-pc-ui-scale)) の N を返す。 */

const scaled = (value) =>
  Number(/^calc\(([\d.]+)px \* var\(--em-pc-ui-scale\)\)$/.exec(value)[1]);

const pixels = (value) => Number(/^([\d.]+)px$/.exec(value)[1]);

/** 操作バーの形（data-bar）ごとのルール。 */
const barRule = (forms, part) =>
  style(`#epsilon-review-material .em-device${forms} ${part}`);

const desktopIcon = scaled(
  controlRule(":is(.em-icon, .em-info > summary)").width,
);
// 局と視点を選ぶボタン、再生、設定。どの形でも幅は変わらない。
const fixedUnits =
  scaled(controlRule(".em-round-trigger").width) +
  scaled(controlRule(".em-seat-trigger").width) +
  2 * desktopIcon;
const stepUnits = scaled(controlRule(".em-icon[data-step]").width),
  bareStepUnits = scaled(
    barRule('[data-bar="compact"]', ".em-icon[data-step]").width,
  );

/** Modern の操作バーの形ごとの幅と、ボタンの幅・バーの高さ（縮尺が 1 のときの px）。 */
export const DESKTOP_BAR = {
  widths: {
    full: fixedUnits + 2 * stepUnits,
    compact: fixedUnits + 2 * bareStepUnits,
  },
  icon: desktopIcon,
  height: scaled(controlRule(".em-playback").height),
};

const rule = (part) => style(`#epsilon-review-material ${part}`);
/** calc(N * var(--w)) の N を返す。 */

const panelUnits = (value) =>
  Number(/^calc\(([\d.]+) \* var\(--w\)\)$/.exec(value)[1]);

const panel = rule(".em-scenario-panel"),
  panelHead = rule(".em-scenario-head"),
  panelPadding = panel.padding.match(/calc\([^)]*\)\)/g).map(panelUnits);

/** calc(Npx * var(--u)) の N を返す。 */
const doraUnits = (value) =>
  Number(/^calc\(([\d.]+)px \* var\(--u\)\)$/.exec(value)[1]);
const dora = rule(".em-dora"),
  doraPadding = dora.padding.match(/calc\([^)]*\)\)/g).map(doraUnits);

/** ドラ表示の牌の間と、左右それぞれの余白（--em-dora-unit が 1 のときの px）。 */
export const DORA_STYLE = {
  gap: doraUnits(dora.gap),
  side: doraPadding[1],
};

/** 卓の右上に開くもしもの欄の、幅の下限（px）、縮尺が 1 のときの高さ（px）、欄の中の縮尺の下限。 */
export const SCENARIO_PANEL_STYLE = {
  minWidth: pixels(panel["min-width"]),
  height:
    panelPadding[0] +
    panelUnits(panelHead["font-size"]) * Number(panelHead["line-height"]) +
    panelUnits(panel.gap) +
    panelUnits(rule(".em-scenario-analyse").height) +
    panelPadding[2],
  minimumScale: Number(
    /max\(([\d.]+), var\(--em-pc-ui-scale\)\)/.exec(panel["--w"])[1],
  ),
};

/**
 * CSS の長さ（px の数と var() を calc() で足し引きした式）を、.em-device に書く CSS 変数 variables で求めた値（px）。
 * variables に無い変数は、var() に書いた既定の値で求める。
 */
function resolveLength(value, variables) {
  const expression = value
    .replace(
      /var\((--[\w-]+)(?:,\s*([^()]+))?\)/g,
      (_, name, fallback) => variables[name] ?? fallback,
    )
    .replaceAll("calc(", "(")
    .replaceAll("px", "");
  assert.match(expression, /^[\d.\s()+*/-]+$/, `Cannot resolve ${value}`);
  return Function(`return ${expression};`)();
}

const doraHud = rule(".em-dora-hud");

/**
 * ドラ表示の左の端の、卓の左の端からの位置と、卓の右上に開くもしもの欄の右の端の、卓の右の端からの位置（px）。
 * stylesheet の値を、.em-device に書く CSS 変数 variables で求める。
 */
export const hudSides = (variables) => ({
  doraLeft: resolveLength(doraHud.left, variables),
  panelRight: resolveLength(panel.right, variables),
});

const smallPanel = rule('.em-scenario-panel[data-place="tableSmall"]');

/** 小さい枠で卓の右上に開く小さいもしもの欄の、幅の下限（px）と、欄の中の縮尺。 */
export const SMALL_SCENARIO_PANEL_STYLE = {
  minWidth: pixels(smallPanel["min-width"]),
  scale: pixels(smallPanel["--w"]),
};

/**
 * もしもの操作の、出す所と形ごとの欄の中の縮尺のいちばん小さい値と、解析のボタンの高さ・印のボタンの幅（欄の中の
 * 縮尺が 1 のときの px）。
 */
export const SCENARIO_BUTTONS = {
  scales: {
    table: SCENARIO_PANEL_STYLE.minimumScale,
    tableSmall: SMALL_SCENARIO_PANEL_STYLE.scale,
    bar: pixels(rule('.em-scenario-panel[data-place="bar"]')["--w"]),
  },
  analyse: panelUnits(rule(".em-scenario-analyse").height),
  icon: panelUnits(rule(".em-scenario-icon").width),
};

const portraitBar = portraitRule(".em-playback");

/** 縦の Modern の画面の操作バーの大きさと、画面の右・上の端からの距離（px）。 */
export const PORTRAIT_BAR = {
  width: pixels(portraitBar.width),
  height: pixels(portraitBar.height),
  right: pixels(portraitBar.right),
  top: pixels(portraitBar.top),
};

export function makeMeld(type, calledIndex = -1) {
  const size = type === "CHI" || type === "PON" ? 3 : 4;
  const tiles = Array.from({ length: size }, (_, i) => String(i + 1) + "m");
  return meld(type, tiles, {
    calledIndex,
    addedIndex: type === "KAKAN" ? 3 : -1,
  });
}

export const VARIANTS = [
  makeMeld("CHI", 0),
  ...[0, 1, 2].map((index) => makeMeld("PON", index)),
  ...[0, 1, 3].map((index) => makeMeld("DAIMINKAN", index)),
  makeMeld("ANKAN"),
  ...[0, 1, 2].map((index) => makeMeld("KAKAN", index)),
];

export const MELD_ROWS = [
  [],
  ...VARIANTS.flatMap((meld) =>
    [1, 2, 3, 4].map((count) =>
      Object.freeze(
        Array.from({ length: count }, () =>
          makeMeld(meld.type, meld.calledIndex),
        ),
      ),
    ),
  ),
  [makeMeld("CHI", 0), makeMeld("PON", 2), makeMeld("KAKAN", 1)],
  [
    makeMeld("CHI", 0),
    makeMeld("ANKAN"),
    makeMeld("KAKAN", 0),
    makeMeld("PON", 1),
  ],
  [
    makeMeld("DAIMINKAN", 3),
    makeMeld("KAKAN", 2),
    makeMeld("CHI", 0),
    makeMeld("PON", 0),
  ],
];

function makeComposition(rowWidth = PLAYER_ROW_WIDTH) {
  const resources = createResources(),
    material = resources.keep(new THREE.MeshBasicMaterial());
  const table = {
    resources,
    pieces: new THREE.Group(),
    handGroup: new THREE.Group(),
    materials: { black: material, ivory: material, back: material },
    tsumogiriBody: [material, material],
    camera: new THREE.PerspectiveCamera(55, 1, 0.1, 160),
    handCamera: new THREE.PerspectiveCamera(),
    tableFrame: new THREE.Group(),
    feltSurface: new THREE.Group(),
    fabricTex: { repeat: new THREE.Vector2() },
    centerGroup: new THREE.Group(),
    riverFrame: [new THREE.Line(), new THREE.Line()],
  };
  table.camera.up.set(0, 0, 1);
  table.handCamera.up.set(0, 0, 1);
  // 最後に合わせたときの各部の位置を残す。テストは composition.fit を直に呼ぶこともある。
  const fitted = createComposition(table, rowWidth);
  let anchors = null;
  const composition = {
    ...fitted,
    fit: (...args) => (anchors = fitted.fit(...args)),
  };
  return {
    table,
    composition,
    /** 最後に合わせたときの各部の位置（composition の Anchors）。まだ合わせていなければ null。 */
    anchors: () => anchors,
    /**
     * カメラを合わせて、操作バーの画面上の矩形を返す。sidebar は、横長の画面で AI の候補と操作バーを卓の右の欄に置く
     * Sidebar の見せ方か。そのときの操作バーは卓の外にあるので、卓の右の外の大きさ 0 の矩形を返す。横長の形の
     * 縮尺は、卓の幅を枠の幅とみなして決める。Modern の操作バーは、枠の大きさで決まる形の幅にする。sides は上家と
     * 下家の名札の置き場（composition の SideRoom）。
     */
    fit(width, height, mode, sidebar = false, sides = null) {
      if (mode === "desktop") {
        const frame = { width, height },
          form = formOf(mode, sidebar),
          scale = uiScale(frame, form);
        const w = Math.round(DESKTOP_BAR.widths[barForm(frame)] * scale),
          h = Math.round(DESKTOP_BAR.height * scale);
        const anchors = composition.fit(
          width,
          height,
          form,
          h,
          scale,
          null,
          sides,
        );
        return sidebar
          ? { x: width, y: 0, w: 0, h: 0 }
          : { x: (width - w) / 2, y: anchors.playbackTop, w, h };
      }
      const anchors = composition.fit(
        width,
        height,
        formOf(mode, sidebar),
        PORTRAIT_BAR.height,
        1,
      );
      // 縦の Sidebar では、再生の操作は卓の下の欄にあるので、欄の全体を返す。
      if (sidebar)
        return {
          x: 0,
          y: anchors.reviewTop,
          w: width,
          h: height - anchors.reviewTop,
        };
      return {
        x: width - PORTRAIT_BAR.width - PORTRAIT_BAR.right,
        y: PORTRAIT_BAR.top,
        w: PORTRAIT_BAR.width,
        h: PORTRAIT_BAR.height,
      };
    },
    dispose: () => resources.dispose(),
  };
}

export function makeTileProjectionFixture(rowWidth = PLAYER_ROW_WIDTH) {
  const fixture = makeComposition(rowWidth),
    previousDocument = globalThis.document;
  // 形のテストでは影の画像の canvas だけを用意し、GPU では描かない。
  globalThis.document = {
    createElement: () => ({
      getContext: () => ({ beginPath() {}, roundRect() {}, fill() {} }),
      remove() {},
    }),
  };
  const tiles = createTileLayer(
    fixture.table,
    { get: () => fixture.table.materials.ivory },
    rowWidth,
  );
  // 形のテストでは、画面に合わせて削らない卓の寸法の範囲に置く（削る形は slots で渡す）。自家の副露を置く手牌の牌面の
  // 下の辺の線は、最後に合わせたカメラのもの。まだ合わせていなければ、横長の Sidebar の 1920×1080 に合わせる。
  const layer = {
    update(frame, slots) {
      if (!fixture.anchors()) fixture.fit(1920, 1080, "desktop", true);
      return tiles.update(
        frame,
        slots ?? tableDimensions(LAYOUT_OF[frame.form]).opponentSlots,
        fixture.anchors().handLine,
      );
    },
  };
  return {
    ...fixture,
    layer,
    dispose() {
      fixture.dispose();
      if (previousDocument === undefined) delete globalThis.document;
      else globalThis.document = previousDocument;
    },
  };
}

export function makeProjectionSnapshot(
  meldsBySeat,
  drawnSeat,
  riverTiles = RIVER_ROWS * RIVER_ROW_TILES,
) {
  return {
    players: meldsBySeat.map((melds, seat) => ({
      score: 25000,
      riichi: false,
      melds,
      hand: Array(13 - 3 * melds.length).fill("1m"),
      draw: seat === drawnSeat ? "2p" : null,
      river: Array.from({ length: riverTiles }, (_, index) =>
        discard("3s", { riichi: index === riverTiles - 1 }),
      ),
    })),
  };
}

export function buildFrame(
  fixture,
  mode,
  meldsBySeat,
  viewSeat,
  drawnSeat,
  reveal,
  animateDraw = true,
  riverTiles,
) {
  return fixture.layer.update({
    snapshot: makeProjectionSnapshot(meldsBySeat, drawnSeat, riverTiles),
    event: { eventType: "tsumo", actor: drawnSeat },
    viewSeat,
    reveal,
    form: formOf(mode),
    animateDraw,
  });
}
