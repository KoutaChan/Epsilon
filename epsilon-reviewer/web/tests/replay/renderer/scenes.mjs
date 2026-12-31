// 描画の試験で使う、画面の大きさ・副露・局面。GPU も DOM も使わない。

import { PerspectiveCamera } from "three";
import { layoutScreen } from "../../../src/replay/layout/screen.ts";
import { createCompositionFitter } from "../../../src/replay/table/renderer/camera/composition.ts";
import { playerRowSpan } from "../../../src/replay/table/renderer/geometry/rows.ts";
import { discard, meld, table } from "../fixtures.mjs";

/** 画面の形と、その卓の枠の大きさ（px）。 */
export const SCREENS = [
  [1920, 1080, "sidebar"],
  [1366, 768, "sidebar"],
  [844, 390, "sidebar"],
  [1920, 1080, "overlay"],
  [1366, 768, "overlay"],
  [844, 390, "overlay"],
  [390, 844, "sidebar"],
  [360, 640, "sidebar"],
  [390, 844, "overlay"],
  [360, 640, "overlay"],
  // 枠の上に余る高さのある、縦に長めの画面。
  [1440, 1000, "sidebar"],
  [1440, 1000, "overlay"],
].map(([width, height, style]) => {
  const screen = layoutScreen({ width, height }, style),
    { layout, frame, sidebar } = screen;
  return {
    name: `${layout} ${style} ${width}x${height}`,
    screen,
    width: Math.round(frame.width - sidebar),
    height: frame.height,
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
export function compose({ screen, width, height }) {
  const camera = new PerspectiveCamera(55, 1, 0.1, 160),
    handCamera = new PerspectiveCamera();
  camera.up.set(0, 0, 1);
  handCamera.up.set(0, 0, 1);
  const { layout, scale } = screen,
    fitter = createCompositionFitter(camera, handCamera, SPAN),
    playbackHeight = 52 * scale,
    hud = Object.fromEntries(
      Object.entries(HUD[layout]).map(([key, value]) => [key, value * scale]),
    ),
    fit = (change = {}) =>
      fitter.fit({
        width,
        height,
        screen,
        playbackHeight,
        hud,
        tagRoom: 0,
        ...change,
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
    i === declared ? discard("3s", "riichi") : discard("3s"),
  );

/** 手牌と 18 枚の河を持つ席の局面。players は席ごとに変える所。 */
export function tableState(players, seats = 4) {
  return table(
    Array.from({ length: seats }, (_, seat) => {
      const fields = players[seat] ?? {};
      return {
        hand: Array(13 - 3 * (fields.melds?.length ?? 0)).fill("1m"),
        river: river(18, 4),
        ...fields,
      };
    }),
    {},
    seats,
  );
}
