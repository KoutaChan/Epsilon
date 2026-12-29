// 描画の試験で使う、画面の大きさ・副露・局面。GPU も DOM も使わない。

import { PerspectiveCamera } from "three";
import {
  LAYOUT_OF,
  screenFrame,
  sidebarWidth,
  uiScale,
} from "../../../src/replay/layout/screenForm.ts";
import { createCompositionFitter } from "../../../src/replay/table/renderer/camera/composition.ts";
import { playerRowSpan } from "../../../src/replay/table/renderer/geometry/rows.ts";
import { discard, meld, player, table } from "../fixtures.mjs";

/** 画面の形ごとの、卓の枠の大きさ（px）と部品の縮尺。 */
export const SCREENS = [
  [1920, 1080, "sidebar"],
  [1366, 768, "sidebar"],
  [844, 390, "sidebar"],
  [1920, 1080, "modern"],
  [1366, 768, "modern"],
  [844, 390, "modern"],
  [390, 844, "portraitSidebar"],
  [360, 640, "portraitSidebar"],
  [390, 844, "portrait"],
  [360, 640, "portrait"],
].map(([screenWidth, screenHeight, form]) => {
  const frame = screenFrame({ width: screenWidth, height: screenHeight }, form),
    column = form === "sidebar" ? sidebarWidth(frame) : 0;
  return {
    name: `${form} ${screenWidth}x${screenHeight}`,
    form,
    width: Math.round(frame.width - column),
    height: frame.height,
    uiScale: uiScale(frame, form),
  };
});

const chi = meld("CHI", ["3m", "2m", "4m"]);
const pon = (calledIndex) => meld("PON", ["P", "P", "P"], { calledIndex });
const daiminkan = meld("DAIMINKAN", ["9s", "9s", "9s", "9s"], {
  calledIndex: 3,
});
const ankan = meld("ANKAN", ["1p", "1p", "1p", "1p"], { calledIndex: -1 });
const kakan = (calledIndex) =>
  meld("KAKAN", ["E", "E", "E", "E"], { calledIndex, addedIndex: 3 });

/** 副露の数・種類・横向きの牌の所が違う列。 */
export const MELD_ROWS = [
  [],
  [chi],
  [pon(2), kakan(0)],
  [chi, pon(1), kakan(2)],
  [chi, chi, pon(0), pon(2)],
  [kakan(0), kakan(1), kakan(2), kakan(0)],
  [daiminkan, ankan, daiminkan, ankan],
];

/** ドラ表示の左の端と大きさ（部品の縮尺が 1 のときの px）。 */
const HUD = {
  desktop: { left: 12, width: 256, height: 90 },
  portrait: { left: 10, width: 126, height: 59 },
};

/** 自家の列を置く幅。 */
export const SPAN = playerRowSpan(MELD_ROWS[4]);

/** 画面に合わせたカメラと、各部の置き場。 */
export function compose({ form, width, height, uiScale }) {
  const camera = new PerspectiveCamera(55, 1, 0.1, 160),
    handCamera = new PerspectiveCamera();
  camera.up.set(0, 0, 1);
  handCamera.up.set(0, 0, 1);
  const fitter = createCompositionFitter(camera, handCamera, SPAN),
    playbackHeight = 52 * uiScale,
    hud = Object.fromEntries(
      Object.entries(HUD[LAYOUT_OF[form]]).map(([key, value]) => [
        key,
        value * uiScale,
      ]),
    ),
    fit = (size = {}) =>
      fitter.fit({
        width,
        height,
        form,
        uiScale,
        playbackHeight,
        hud,
        sides: { left: 0, right: 0, tag: 0 },
        ...size,
      });
  return {
    fit,
    composition: fit(),
    playbackHeight,
    table: { camera, width, height },
    hand: { camera: handCamera, width, height },
  };
}

/** 立直の宣言牌を declared 枚目に持つ、count 枚の河。 */
export const river = (count, declared = -1) =>
  Array.from({ length: count }, (_, i) =>
    discard("3s", { riichi: i === declared }),
  );

/** 手牌と 18 枚の河を持つ席の局面。players は席ごとに変える所。 */
export function tableState(players, seats = 4) {
  return table(
    {
      players: Array.from({ length: seats }, (_, seat) => {
        const fields = players[seat] ?? {};
        return player({
          hand: Array(13 - 3 * (fields.melds?.length ?? 0)).fill("1m"),
          river: river(18, 4),
          ...fields,
        });
      }),
    },
    seats,
  );
}
