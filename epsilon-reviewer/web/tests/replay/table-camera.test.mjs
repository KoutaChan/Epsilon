import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import {
  CANDIDATE_COLUMN_RIGHT,
  DESKTOP_REFERENCE_WIDTH,
  isOnTable,
  MODERN_SIDE,
  SCENARIO_PANEL,
  scenarioPlace,
  screenFrame,
  sidebarWidth,
  SMALL_SCENARIO_PANEL,
  uiScale,
} from "../../src/features/replay/screen/screenForm.ts";
import { screenVariables } from "../../src/features/replay/screen/screenStyle.ts";
import { FRAMINGS } from "../../src/features/replay/table/renderer/framing.ts";
import { TAG_ROOM } from "../../src/features/replay/table/renderer/nameTags.ts";
import {
  local,
  projectPoint,
  screenBounds,
  tableDimensions,
} from "../../src/features/replay/table/renderer/projection.ts";
import { createResources } from "../../src/features/replay/table/renderer/resources.ts";
import {
  FELT_CORNER,
  FELT_SIZE,
} from "../../src/features/replay/table/renderer/tableMetrics.ts";
import {
  createTableRim,
  TABLE_RAIL,
  TABLE_TRIM,
} from "../../src/features/replay/table/renderer/tableRim.ts";
import {
  playerRowSpan,
  RIVER_ROW_TILES,
  RIVER_ROWS,
} from "../../src/features/replay/table/renderer/tileLayout.ts";
import { positionDrawArrival } from "../../src/features/replay/table/renderer/tiles.ts";
import {
  buildFrame,
  DESKTOP_BAR,
  EPSILON,
  formOf,
  hudSides,
  LONG_RIVER,
  makeMeld,
  makeProjectionSnapshot,
  makeTileProjectionFixture,
  PORTRAIT_BAR,
  SCREEN_SIZES,
  VARIANTS,
} from "./table-fixtures.mjs";

function screenRectanglesOverlap(a, b) {
  return (
    a.x < b.x + b.w - EPSILON &&
    a.x + a.w > b.x + EPSILON &&
    a.y < b.y + b.h - EPSILON &&
    a.y + a.h > b.y + EPSILON
  );
}

test("fixed cameras and felt contain complete rows including hidden hands and added kans", () => {
  const fixture = makeTileProjectionFixture();
  try {
    for (const [width, height, mode, sidebar] of SCREEN_SIZES) {
      fixture.fit(width, height, mode, sidebar);
      const { feltSurface } = fixture.table;
      const felt = {
        minX: (-FELT_SIZE / 2) * feltSurface.scale.x,
        maxX: (FELT_SIZE / 2) * feltSurface.scale.x,
        minY: (-FELT_SIZE / 2) * feltSurface.scale.y,
        maxY: (FELT_SIZE / 2) * feltSurface.scale.y,
      };
      for (const melds of [
        [],
        ...VARIANTS.map((m) =>
          Array.from({ length: 4 }, () => makeMeld(m.type, m.calledIndex)),
        ),
      ])
        for (const reveal of [true, false]) {
          buildFrame(
            fixture,
            mode,
            Array.from({ length: 4 }, () => melds),
            0,
            0,
            reveal,
            false,
          );
          for (const group of fixture.table.pieces.children.filter(
            (g) => g.isGroup && g.userData.kind !== "river",
          )) {
            group.updateWorldMatrix(true, true);
            const box = new THREE.Box3().setFromObject(group);
            assert.ok(
              box.min.x >= felt.minX &&
                box.max.x <= felt.maxX &&
                box.min.y >= felt.minY &&
                box.max.y <= felt.maxY,
              `${width}x${height}: a player row extends beyond the felt`,
            );
            const rect = screenBounds(
              [group],
              fixture.table.camera,
              width,
              height,
            );
            assert.ok(
              rect.x >= -EPSILON &&
                rect.x + rect.w <= width + EPSILON &&
                rect.y >= -EPSILON &&
                rect.y + rect.h <= height + EPSILON,
              `${width}x${height}: a standing tile or added kan leaves the table camera`,
            );
          }
        }
    }
  } finally {
    fixture.dispose();
  }
});

test("foreground hands and melds avoid rivers, other players and controls throughout draw animation", () => {
  const fixture = makeTileProjectionFixture();
  const meldsBySeat = [
    [],
    [makeMeld("CHI", 0), makeMeld("KAKAN", 1), makeMeld("PON", 2)],
    [makeMeld("PON", 1)],
    Array.from({ length: 4 }, () => makeMeld("DAIMINKAN", 3)),
  ];
  try {
    for (const [width, height, mode, sidebar] of SCREEN_SIZES) {
      const controls = fixture.fit(width, height, mode, sidebar);
      for (let viewSeat = 0; viewSeat < 4; viewSeat++)
        for (let drawnSeat = 0; drawnSeat < 4; drawnSeat++)
          for (const reveal of [true, false]) {
            const { arrival } = buildFrame(
              fixture,
              mode,
              meldsBySeat,
              viewSeat,
              drawnSeat,
              reveal,
            );
            // 自家の副露は卓の上でも、手牌と同じ高さの卓の角に置く手前の牌として見る。
            const pieces = fixture.table.pieces.children.filter(
                (g) => g.isGroup,
              ),
              ownMelds = pieces.filter(
                (g) =>
                  g.userData.seat === "south" && g.userData.kind === "meld",
              ),
              tableTiles = pieces.filter((g) => !ownMelds.includes(g));
            for (const remaining of [0, 1]) {
              positionDrawArrival(arrival, remaining);
              const tableBoxes = tableTiles.map((g) =>
                screenBounds([g], fixture.table.camera, width, height),
              );
              for (const box of tableBoxes)
                assert.equal(
                  screenRectanglesOverlap(box, controls),
                  false,
                  `${width}x${height}: controls cover a table tile`,
                );
              const handBoxes = fixture.table.handGroup.children
                  .filter((g) => g.isGroup)
                  .map((g) =>
                    screenBounds([g], fixture.table.handCamera, width, height),
                  ),
                frontBoxes = [
                  ...handBoxes,
                  ...ownMelds.map((g) =>
                    screenBounds([g], fixture.table.camera, width, height),
                  ),
                ];
              for (const box of frontBoxes) {
                assert.ok(
                  box.x >= -EPSILON &&
                    box.x + box.w <= width + EPSILON &&
                    box.y >= -EPSILON &&
                    box.y + box.h <= height + EPSILON,
                  `${width}x${height}: a foreground hand or meld leaves the viewport`,
                );
                assert.equal(
                  screenRectanglesOverlap(box, controls),
                  false,
                  `${width}x${height}: controls cover a foreground tile`,
                );
                for (const other of tableBoxes)
                  assert.equal(
                    screenRectanglesOverlap(box, other),
                    false,
                    `${width}x${height}, seat ${viewSeat}: a foreground tile covers a table tile`,
                  );
              }
              const gap =
                Math.min(...handBoxes.map((b) => b.y)) -
                Math.max(...tableBoxes.map((b) => b.y + b.h));
              assert.ok(
                gap >= 6,
                `${width}x${height}: only ${gap.toFixed(2)}px separate the table and foreground row`,
              );
            }
          }
    }
  } finally {
    fixture.dispose();
  }
});

test("changing meld counts, viewpoint and reveal settings keeps both camera projections fixed", () => {
  const fixture = makeTileProjectionFixture();
  try {
    for (const [width, height, mode, sidebar] of SCREEN_SIZES) {
      fixture.fit(width, height, mode, sidebar);
      const cameras = () =>
        [fixture.table.camera, fixture.table.handCamera].flatMap((camera) => [
          ...camera.matrixWorld.elements,
          ...camera.projectionMatrix.elements,
        ]);
      const original = cameras();
      for (const melds of [
        [],
        [makeMeld("PON", 0)],
        Array.from({ length: 4 }, () => makeMeld("DAIMINKAN", 3)),
      ])
        for (let viewSeat = 0; viewSeat < 4; viewSeat++)
          for (const reveal of [true, false]) {
            buildFrame(
              fixture,
              mode,
              Array.from({ length: 4 }, () => melds),
              viewSeat,
              viewSeat,
              reveal,
              false,
            );
            fixture.fit(width, height, mode, sidebar);
            assert.deepEqual(
              cameras(),
              original,
              "a replay update moved a camera",
            );
          }
    }
  } finally {
    fixture.dispose();
  }
});

test("a river of twenty tiles keeps the table of three river rows: the cameras, the felt, the centre display and the river frame stay as they are, and every river tile lies at the depth of one of the three rows", () => {
  const fixture = makeTileProjectionFixture();
  try {
    for (const [width, height, mode, sidebar] of SCREEN_SIZES) {
      fixture.fit(width, height, mode, sidebar);
      const {
        camera,
        handCamera,
        tableFrame,
        feltSurface,
        centerGroup,
        riverFrame,
        pieces,
      } = fixture.table;
      const table = () => [
        ...[camera, handCamera].flatMap((c) => [
          ...c.matrixWorld.elements,
          ...c.projectionMatrix.elements,
        ]),
        ...[tableFrame, feltSurface, centerGroup, ...riverFrame].flatMap((o) =>
          o.scale.toArray(),
        ),
      ];
      const original = table(),
        d = tableDimensions(mode);
      for (const riverTiles of [12, 18, 19, 20]) {
        const label = `${width}x${height} ${mode}, ${riverTiles} river tiles`;
        buildFrame(
          fixture,
          mode,
          [[], [], [], []],
          0,
          0,
          true,
          false,
          riverTiles,
        );
        fixture.fit(width, height, mode, sidebar);
        assert.deepEqual(table(), original, `${label}: the table changed`);
        const river = pieces.children.filter(
          (g) => g.isGroup && g.userData.kind === "river",
        );
        assert.equal(river.length, 4 * riverTiles, label);
        for (const group of river) {
          // 牌の中心を、その席から見た奥行きに直す。
          const angle = local(group.userData.seat, 0, 0).angle,
            depth =
              group.position.x * Math.sin(angle) -
              group.position.y * Math.cos(angle),
            row = (depth - d.riverRadius) / d.pitchY;
          assert.ok(
            [0, 1, 2].some((r) => Math.abs(row - r) < 1e-9),
            `${label}: a ${group.userData.seat} river tile lies ${row.toFixed(3)} rows out`,
          );
        }
      }
    }
  } finally {
    fixture.dispose();
  }
});

test("a desktop frame of any size shows the same picture, scaled with the frame", () => {
  // 4 つポンした列で比べる。ツモ牌のラベルは基準の幅より広い枠でも大きくならず、牌の下にはその高さを残す。
  // 長い列では牌が小さく、基準より狭い枠でその高さを足すので、基準の幅からの枠で比べる。槓を 3 つ以上した列は、
  // Modern で候補欄の間に収めると基準の幅でも牌が小さく、その高さを足すので比べない。
  const fixture = makeTileProjectionFixture(
    playerRowSpan(Array.from({ length: 4 }, () => makeMeld("PON", 0))),
  );
  try {
    for (const form of ["modern", "sidebar"]) {
      const pictures = [1920, DESKTOP_REFERENCE_WIDTH, 1600, 2560].map(
        (width) => {
          const height = (width * 9) / 16,
            scale = width / DESKTOP_REFERENCE_WIDTH;
          const anchors = fixture.composition.fit(
            width,
            height,
            form,
            DESKTOP_BAR.height * scale,
            scale,
          );
          const { camera, handCamera, feltSurface } = fixture.table;
          // カメラの位置と投影、卓面の広げ方は枠の大きさによらず、各部の位置は枠の高さに比例する。
          return [
            ...camera.position.toArray(),
            ...camera.projectionMatrix.elements,
            ...handCamera.position.toArray(),
            ...handCamera.projectionMatrix.elements,
            ...feltSurface.scale.toArray(),
            anchors.handTop / height,
            anchors.playbackTop / height,
            anchors.hudTop / height,
          ];
        },
      );
      for (const picture of pictures.slice(1))
        picture.forEach((value, index) =>
          assert.ok(
            Math.abs(value - pictures[0][index]) < 1e-9,
            `${form}: number ${index} of the picture changes with the frame size`,
          ),
        );
    }
  } finally {
    fixture.dispose();
  }
});

test("the Sidebar leaves room for the own name tag below the foreground tiles, and the Modern bar keeps its scaled distance from the hand", () => {
  for (const melds of [
    [],
    [makeMeld("PON", 0), makeMeld("CHI", 0)],
    Array.from({ length: 4 }, () => makeMeld("DAIMINKAN", 3)),
  ]) {
    const fixture = makeTileProjectionFixture(playerRowSpan(melds));
    try {
      for (const [width, height, mode, sidebar] of [
        ...SCREEN_SIZES.filter(([, , mode]) => mode === "desktop"),
        [1280, 720, "desktop", false],
        [1280, 720, "desktop", true],
      ]) {
        const controls = fixture.fit(width, height, mode, sidebar),
          form = formOf(mode, sidebar);
        buildFrame(
          fixture,
          mode,
          Array.from({ length: 4 }, () => melds),
          0,
          0,
          true,
          false,
        );
        // 手前の牌は、手牌と、卓の右手前の角に置く自家の副露。
        const { camera, handCamera, handGroup, pieces } = fixture.table,
          bottomOf = (group, view) => {
            const box = screenBounds([group], view, width, height);
            return box.y + box.h;
          };
        const tileBottom = Math.max(
            ...handGroup.children
              .filter((g) => g.isGroup)
              .map((g) => bottomOf(g, handCamera)),
            ...pieces.children
              .filter(
                (g) =>
                  g.isGroup &&
                  g.userData.seat === "south" &&
                  g.userData.kind === "meld",
              )
              .map((g) => bottomOf(g, camera)),
          ),
          label = `${width}x${height}, ${form}, ${melds.length} melds`;
        // Sidebar の自家の名札は、手前の牌の下に、その上の「リーチ」の文字ごと入る。
        if (sidebar) {
          assert.ok(
            height - tileBottom >=
              TAG_ROOM * uiScale({ width, height }, form) - 0.5,
            `${label}: ${(height - tileBottom).toFixed(2)}px are left below the foreground tiles`,
          );
          continue;
        }
        assert.ok(
          tileBottom <= controls.y + EPSILON,
          `${label}: the foreground tiles reach under the bar`,
        );
        // Modern の操作バーは、手前の手牌の囲みから縮尺どおりの間だけ離す。
        const row = screenBounds(
          [fixture.composition.handEnvelope],
          handCamera,
          width,
          height,
        );
        assert.ok(
          controls.y - (row.y + row.h) >=
            FRAMINGS.modern.bar.gap * uiScale({ width, height }, form) - 1e-6,
          `${width}x${height}, ${melds.length} melds: the bar comes closer to the hand than its scaled distance`,
        );
      }
    } finally {
      fixture.dispose();
    }
  }
});

/**
 * 画面の大きさに合わせたドラ表示（供託・本場を含む）の箱と、操作バーの高さと、部品の縮尺。横長の形では 1920×1080 の
 * ドラ表示と同じ形の箱を縮尺に合わせて左上に、縦の形では 360〜390 px 幅の画面のドラ表示の箱を左上に置く。
 */
function hudOf(width, height, mode, sidebar) {
  if (mode !== "desktop")
    return {
      hud: { left: 10, width: 126, height: 58 },
      bar: PORTRAIT_BAR.height,
      scale: 1,
    };
  const scale = uiScale({ width, height }, formOf(mode, sidebar));
  return {
    hud: { left: 12 * scale, width: 256 * scale, height: 104 * scale },
    bar: DESKTOP_BAR.height * scale,
    scale,
  };
}

test("no tile of the other players' rows enters the dora display, with or without four called melds", () => {
  const pons = Array.from({ length: 4 }, () => makeMeld("PON", 0));
  for (const meldsBySeat of [
    [[], [], [], []],
    [pons, pons, pons, pons],
  ]) {
    const fixture = makeTileProjectionFixture(playerRowSpan(meldsBySeat[0]));
    try {
      for (const [width, height, mode, sidebar] of SCREEN_SIZES) {
        const form = formOf(mode, sidebar),
          { hud, bar, scale } = hudOf(width, height, mode, sidebar);
        const anchors = fixture.composition.fit(
          width,
          height,
          form,
          bar,
          scale,
          hud,
        );
        const d = tableDimensions(mode);
        for (const seat of ["west", "north", "east"]) {
          const slot = anchors.slots[seat],
            full = d.opponentSlots[seat];
          assert.ok(
            slot.left >= full.left - EPSILON &&
              slot.right <= full.right + EPSILON,
            `${width}x${height} ${form}: the ${seat} range grows`,
          );
        }
        fixture.layer.update(
          {
            snapshot: makeProjectionSnapshot(meldsBySeat, 1),
            event: { eventType: "tsumo", actor: 1 },
            viewSeat: 0,
            reveal: true,
            form,
            animateDraw: false,
          },
          anchors.slots,
        );
        const margin = 2 * scale;
        for (const group of fixture.table.pieces.children.filter(
          (g) => g.isGroup && ["hand", "meld"].includes(g.userData.kind),
        )) {
          const box = screenBounds(
            [group],
            fixture.table.camera,
            width,
            height,
          );
          assert.ok(
            box.x >= hud.left + hud.width + margin ||
              box.y >= anchors.hudTop + hud.height + margin ||
              box.x + box.w <= hud.left - margin,
            `${width}x${height} ${form}, ${meldsBySeat[1].length} melds: a ${group.userData.seat} tile at ${box.x.toFixed(0)},${box.y.toFixed(0)} enters the dora display`,
          );
        }
      }
    } finally {
      fixture.dispose();
    }
  }
});

test("no tile of the other players' rows enters the what-if panel where it opens on the table, with or without four called melds", () => {
  const pons = Array.from({ length: 4 }, () => makeMeld("PON", 0));
  // もしもの欄を卓の右上に開く画面の大きさと見せ方。Sidebar では、卓は枠から右の欄を引いた残りに収まる。16:9 より
  // 横長の画面では、欄は枠の右に余る幅の分だけ卓の右の端より右に開く。
  const screens = [
    ...[
      [1280, 720],
      [1366, 768],
      [1920, 1080],
      [1920, 936],
      [2560, 1080],
    ].flatMap((size) => [
      [...size, "sidebar"],
      [...size, "modern"],
    ]),
    ...[
      [1024, 600],
      [932, 430],
      [844, 390],
      [740, 360],
      [667, 375],
    ].map((size) => [...size, "modern"]),
  ];
  for (const meldsBySeat of [
    [[], [], [], []],
    [pons, pons, pons, pons],
  ]) {
    const fixture = makeTileProjectionFixture(playerRowSpan(meldsBySeat[0]));
    try {
      for (const [viewportWidth, viewportHeight, form] of screens) {
        const label = `${viewportWidth}x${viewportHeight} ${form}`,
          frame = screenFrame(
            { width: viewportWidth, height: viewportHeight },
            form,
          ),
          place = scenarioPlace(frame, form),
          scale = uiScale(frame, form),
          width = frame.width - (form === "sidebar" ? sidebarWidth(frame) : 0),
          { height } = frame;
        assert.ok(isOnTable(place), `${label}: the panel opens off the table`);
        // ドラ表示の幅と画面の端からの間は画面の形が決める値、高さは 1920×1080 のドラ表示と同じ比にする。
        const variables = screenVariables({ form, frame }),
          sides = hudSides(variables),
          hud = {
            left: sides.doraLeft,
            width: parseFloat(variables["--em-dora-width"]),
            height: 104 * scale,
          };
        const anchors = fixture.composition.fit(
          width,
          height,
          form,
          DESKTOP_BAR.height * scale,
          scale,
          hud,
        );
        fixture.layer.update(
          {
            snapshot: makeProjectionSnapshot(meldsBySeat, 1),
            event: { eventType: "tsumo", actor: 1 },
            viewSeat: 0,
            reveal: true,
            form,
            animateDraw: false,
          },
          anchors.slots,
        );
        // 欄は、ドラ表示と同じ高さの所に、卓の絵の右の端からドラ表示と同じだけ離して開く。
        const small = place === "tableSmall",
          left =
            width -
            sides.panelRight -
            Math.max(
              hud.width,
              small ? SMALL_SCENARIO_PANEL.minWidth : SCENARIO_PANEL.minWidth,
            ),
          bottom =
            anchors.hudTop +
            SCENARIO_PANEL.height *
              (small
                ? SMALL_SCENARIO_PANEL.scale
                : Math.max(SCENARIO_PANEL.minimumScale, scale)),
          margin = 2 * scale;
        for (const group of fixture.table.pieces.children.filter(
          (g) => g.isGroup && ["hand", "meld"].includes(g.userData.kind),
        )) {
          const box = screenBounds(
            [group],
            fixture.table.camera,
            width,
            height,
          );
          assert.ok(
            box.x + box.w <= left - margin || box.y >= bottom + margin,
            `${label}, ${meldsBySeat[1].length} melds: a ${group.userData.seat} tile at ${box.x.toFixed(0)},${box.y.toFixed(0)} enters the what-if panel at ${left.toFixed(0)},${anchors.hudTop.toFixed(0)}`,
          );
        }
      }
    } finally {
      fixture.dispose();
    }
  }
});

test("on portrait screens the dora display sits above the table and leaves the table size as it is", () => {
  const fixture = makeTileProjectionFixture();
  try {
    for (const [width, height, mode, sidebar] of SCREEN_SIZES.filter(
      ([, , mode]) => mode === "portrait",
    )) {
      const form = formOf(mode, sidebar),
        { hud, bar, scale } = hudOf(width, height, mode, sidebar);
      fixture.composition.fit(width, height, form, bar, scale);
      const bare = fixture.table.camera.position.clone();
      fixture.composition.fit(width, height, form, bar, scale, hud);
      assert.ok(
        fixture.table.camera.position.distanceTo(bare) < EPSILON,
        `${width}x${height} ${form}: the dora display shrinks the table`,
      );
    }
  } finally {
    fixture.dispose();
  }
});

test("a repeated fit with the same viewport, layout, controls and table style reuses the cameras", () => {
  const fixture = makeTileProjectionFixture();
  try {
    const scale = 1366 / DESKTOP_REFERENCE_WIDTH;
    const first = fixture.composition.fit(1366, 768, "modern", 59, scale);
    const projection = fixture.table.camera.projectionMatrix.elements.slice();
    fixture.table.camera.projectionMatrix.elements[8] = 99;
    assert.equal(
      fixture.composition.fit(1366, 768, "modern", 59, scale),
      first,
    );
    assert.equal(fixture.table.camera.projectionMatrix.elements[8], 99);
    const refitted = fixture.composition.fit(1366, 768, "modern", 60, scale);
    assert.notEqual(refitted, first);
    assert.notEqual(fixture.table.camera.projectionMatrix.elements[8], 99);
    assert.notEqual(
      fixture.composition.fit(1366, 768, "sidebar", 60, scale),
      refitted,
      "switching the table style refits the cameras",
    );
    assert.notEqual(
      fixture.composition.fit(1366, 768, "sidebar", 60, 1),
      fixture.composition.fit(1366, 768, "sidebar", 60, scale),
      "a new scale refits the cameras",
    );
    fixture.composition.fit(1366, 768, "modern", 59, scale);
    assert.deepEqual(
      fixture.table.camera.projectionMatrix.elements,
      projection,
    );
  } finally {
    fixture.dispose();
  }
});

test("a record-wide measured row contains every draw and later call without moving the cameras", () => {
  const records = [
    [],
    [makeMeld("PON", 1)],
    [makeMeld("CHI", 0), makeMeld("KAKAN", 2)],
    [makeMeld("CHI", 0), makeMeld("PON", 2), makeMeld("ANKAN")],
    Array.from({ length: 4 }, () => makeMeld("DAIMINKAN", 3)),
  ];
  for (const finalMelds of records) {
    const stages = Array.from({ length: finalMelds.length + 1 }, (_, count) =>
      finalMelds.slice(0, count),
    );
    const rowWidth = Math.max(...stages.map(playerRowSpan));
    const fixture = makeTileProjectionFixture(rowWidth);
    try {
      for (const [width, height, mode, sidebar] of SCREEN_SIZES) {
        const controls = fixture.fit(width, height, mode, sidebar);
        const cameras = () =>
          [fixture.table.camera, fixture.table.handCamera].flatMap((camera) => [
            ...camera.matrixWorld.elements,
            ...camera.projectionMatrix.elements,
          ]);
        const original = cameras();
        const handEnvelope = screenBounds(
          [fixture.composition.handEnvelope],
          fixture.table.handCamera,
          width,
          height,
        );
        const fitsInside = (box, container) =>
          box.x >= container.x - EPSILON &&
          box.x + box.w <= container.x + container.w + EPSILON &&
          box.y >= container.y - EPSILON &&
          box.y + box.h <= container.y + container.h + EPSILON;
        const screen = { x: 0, y: 0, w: width, h: height };
        for (const melds of stages)
          for (const reveal of [true, false]) {
            const { arrival } = buildFrame(
              fixture,
              mode,
              Array.from({ length: 4 }, () => melds),
              0,
              0,
              reveal,
            );
            fixture.fit(width, height, mode, sidebar);
            assert.deepEqual(
              cameras(),
              original,
              "a later call changed the camera selected for the whole record",
            );
            for (const remaining of [0, 1]) {
              positionDrawArrival(arrival, remaining);
              const front = fixture.table.handGroup.children
                .filter((group) => group.isGroup)
                .map((group) =>
                  screenBounds(
                    [group],
                    fixture.table.handCamera,
                    width,
                    height,
                  ),
                );
              const table = fixture.table.pieces.children
                .filter((group) => group.isGroup)
                .map((group) =>
                  screenBounds([group], fixture.table.camera, width, height),
                );
              for (const box of [...front, ...table]) {
                assert.ok(
                  fitsInside(box, screen),
                  `${width}x${height}, row ${rowWidth}: a tile leaves the viewport`,
                );
                assert.equal(
                  screenRectanglesOverlap(box, controls),
                  false,
                  `${width}x${height}, row ${rowWidth}: controls cover a tile`,
                );
              }
              for (const box of front) {
                assert.ok(
                  fitsInside(box, handEnvelope),
                  `${width}x${height}, row ${rowWidth}: a foreground tile leaves its reserved hand envelope`,
                );
                for (const other of table)
                  assert.equal(
                    screenRectanglesOverlap(box, other),
                    false,
                    `${width}x${height}, row ${rowWidth}: the foreground covers a table tile`,
                  );
              }
            }
          }
      }
    } finally {
      fixture.dispose();
    }
  }
});

test("on landscape tables the opposite hand looks a little smaller than the opposite river and at least 0.4 as wide as the foreground hand, and portrait tables keep the opposite hand as wide as its river", () => {
  const fixture = makeTileProjectionFixture(playerRowSpan([]));
  const center = new THREE.Vector3();
  try {
    for (const [width, height, mode, sidebar] of SCREEN_SIZES) {
      fixture.fit(width, height, mode, sidebar);
      buildFrame(fixture, mode, [[], [], [], []], 0, -1, true, false);
      // 隣り合う 2 枚の牌の中心の間（牌の幅に比例する）を、画面の上で比べる。
      const pitch = (groups, camera, first = 6) => {
        const [a, b] = [groups[first], groups[first + 1]].map((group) => {
          group.updateWorldMatrix(true, false);
          return projectPoint(
            center.setFromMatrixPosition(group.matrixWorld),
            camera,
            width,
            height,
          );
        });
        return Math.hypot(a.x - b.x, a.y - b.y);
      };
      const pieces = (parent, kind, seat) =>
        parent.children.filter(
          (g) =>
            g.isGroup && g.userData.kind === kind && g.userData.seat === seat,
        );
      const own = pitch(
          pieces(fixture.table.handGroup, "hand", "south"),
          fixture.table.handCamera,
        ),
        opposite = pitch(
          pieces(fixture.table.pieces, "hand", "north"),
          fixture.table.camera,
        ),
        river = pitch(
          pieces(fixture.table.pieces, "river", "north"),
          fixture.table.camera,
          1,
        ),
        label = `${width}x${height} ${mode}`;
      const [low, high] = mode === "desktop" ? [0.72, 0.9] : [0.9, 1.1];
      assert.ok(
        opposite / river >= low && opposite / river <= high,
        `${label}: the opposite hand is ${(opposite / river).toFixed(2)} times as wide as its river`,
      );
      // 手前の手牌は対面の手牌から決めた大きさまで。横長の画面では上家と下家の列の線の内に収まる大きさに、縦の画面では
      // 画面の幅に止まるので、手前の牌はその比の大きさより小さいことがある。
      assert.ok(
        opposite / own >= 0.4,
        `${label}: the opposite hand is ${(opposite / own).toFixed(3)} times as wide as the foreground hand`,
      );
    }
  } finally {
    fixture.dispose();
  }
});

test("on landscape tables both ends of the foreground row stay at least half a foreground tile inside the lines of the side rows carried down to the foreground hand, unless the faces would become unreadable", () => {
  const center = new THREE.Vector3();
  for (const rows of [
    [],
    Array.from({ length: 4 }, () => makeMeld("PON", 0)),
  ]) {
    const fixture = makeTileProjectionFixture(playerRowSpan(rows));
    try {
      for (const [width, height, mode, sidebar] of SCREEN_SIZES) {
        if (mode !== "desktop") continue;
        fixture.fit(width, height, mode, sidebar);
        buildFrame(fixture, mode, [rows, [], [], []], 0, -1, true, false);
        const pieces = (parent, seat) =>
          parent.children.filter(
            (g) =>
              g.isGroup &&
              g.userData.seat === seat &&
              (g.userData.kind === "hand" || g.userData.kind === "meld"),
          );
        const at = (group, camera) => {
          group.updateWorldMatrix(true, false);
          return projectPoint(
            center.setFromMatrixPosition(group.matrixWorld),
            camera,
            width,
            height,
          );
        };
        const own = pieces(fixture.table.handGroup, "south"),
          boxes = own.map((g) =>
            screenBounds([g], fixture.table.handCamera, width, height),
          ),
          left = Math.min(...boxes.map((b) => b.x)),
          right = Math.max(...boxes.map((b) => b.x + b.w)),
          top = Math.min(...boxes.map((b) => b.y));
        // 手前の牌 1 枚の幅。手前の手牌は正面から映るので、牌の矩形の幅が牌の幅になる。
        const pitch = screenBounds(
          [own.find((g) => g.userData.kind === "hand")],
          fixture.table.handCamera,
          width,
          height,
        ).w;
        // 上家と下家の手牌の牌は列の真ん中の線の上に置くので、その両端の牌を通る直線を手前の手牌の上の端まで延ばす。
        const lineAt = (seat) => {
          const points = pieces(fixture.table.pieces, seat)
            .filter((g) => g.userData.kind === "hand")
            .map((g) => at(g, fixture.table.camera))
            .sort((a, b) => a.y - b.y);
          const [a, b] = [points[0], points.at(-1)];
          return a.x + ((b.x - a.x) * (top - a.y)) / (b.y - a.y);
        };
        const label = `${width}x${height}${sidebar ? " sidebar" : ""}, ${rows.length} melds`;
        // 小さい画面では、手前の牌面の字の幅を 18px は残す（字の板は牌の幅の 0.9）。
        if (pitch * 0.9 <= 18.5) continue;
        assert.ok(
          left - lineAt("west") >= 0.45 * pitch,
          `${label}: the foreground row starts ${((left - lineAt("west")) / pitch).toFixed(2)} tiles inside the left row`,
        );
        assert.ok(
          lineAt("east") - right >= 0.45 * pitch,
          `${label}: the foreground row ends ${((lineAt("east") - right) / pitch).toFixed(2)} tiles inside the right row`,
        );
      }
    } finally {
      fixture.dispose();
    }
  }
});

test("the desktop hand stays right below the table, which ends where the side rows may reach, with the near river beyond it, also in tall windows and with a long river", () => {
  const rows = [
    [],
    [makeMeld("PON", 0)],
    [makeMeld("PON", 0), makeMeld("CHI", 0), makeMeld("PON", 1)],
    Array.from({ length: 4 }, () => makeMeld("DAIMINKAN", 3)),
  ];
  for (const riverTiles of [RIVER_ROWS * RIVER_ROW_TILES, LONG_RIVER])
    for (const melds of rows) {
      const fixture = makeTileProjectionFixture(playerRowSpan(melds));
      try {
        for (const [width, height, sidebar] of [
          [1920, 1080],
          [1920, 936],
          [1366, 768],
          [1536, 730],
          [1280, 1200],
          [1000, 1100],
          [900, 1400],
        ].flatMap((size) => [
          [...size, false],
          [...size, true],
        ])) {
          fixture.fit(width, height, "desktop", sidebar);
          // 左の席のツモ牌と副露は、その列の手前の端に並ぶ。
          buildFrame(
            fixture,
            "desktop",
            Array.from({ length: 4 }, () => melds),
            0,
            3,
            true,
            false,
            riverTiles,
          );
          const { camera, handCamera, pieces, handGroup } = fixture.table,
            label = `${width}x${height}, ${riverTiles} river tiles, ${melds.length} melds`;
          const bottom = (groups) =>
            Math.max(
              ...groups.map((group) => {
                const box = screenBounds([group], camera, width, height);
                return box.y + box.h;
              }),
            );
          // 卓の牌。自家の副露は、手牌と同じ高さの卓の角に置く手前の牌なので除く。
          const tiles = pieces.children.filter(
              (g) =>
                g.isGroup &&
                !(g.userData.seat === "south" && g.userData.kind === "meld"),
            ),
            river = tiles.filter(
              (g) => g.userData.kind === "river" && g.userData.seat === "south",
            );
          assert.equal(river.length, riverTiles);
          const handTop = Math.min(
            ...handGroup.children
              .filter((g) => g.isGroup)
              .map((g) => screenBounds([g], handCamera, width, height).y),
          );
          // 余った高さは卓と手牌の間に入らない。背の高い画面でも、手牌は卓のすぐ下にある。卓の手前の端は上家と下家の
          // 列を置ける範囲の手前の端で、副露 4 つの列はそこまで届く。
          const below = handTop - bottom(tiles);
          assert.ok(
            below >= 6 && (melds.length < 4 || below <= 30),
            `${label}: ${below.toFixed(2)}px separate the table and the hand`,
          );
          // 手前の河は、左右の席の列を置ける範囲の手前の端より奥で終わる。
          const beyond = handTop - bottom(river);
          assert.ok(
            beyond >= 6 && beyond >= below - 1e-6,
            `${label}: ${beyond.toFixed(2)}px of felt lie between the near river and the hand`,
          );
        }
      } finally {
        fixture.dispose();
      }
    }
});

test("the two lines on the felt circle every river tile and stay inside the other players' rows, also with a river of twenty-two tiles and four called melds", () => {
  for (const riverTiles of [RIVER_ROWS * RIVER_ROW_TILES, LONG_RIVER])
    for (const melds of [
      [],
      Array.from({ length: 4 }, () => makeMeld("DAIMINKAN", 3)),
    ]) {
      const fixture = makeTileProjectionFixture(playerRowSpan(melds));
      try {
        for (const [width, height, mode, sidebar] of [
          [1920, 1080, "desktop", true],
          [1920, 1080, "desktop", false],
          [844, 390, "desktop", true],
          [390, 844, "portrait", false],
        ]) {
          fixture.fit(width, height, mode, sidebar);
          buildFrame(
            fixture,
            mode,
            Array.from({ length: 4 }, () => melds),
            0,
            1,
            false,
            false,
            riverTiles,
          );
          const [inner, outer] = fixture.table.riverFrame.map(
              (line) => line.scale.x,
            ),
            label = `${width}x${height} ${mode}, ${riverTiles} river tiles, ${melds.length} melds`;
          assert.ok(inner < outer, `${label}: the lines are in order`);
          for (const group of fixture.table.pieces.children.filter(
            (g) => g.isGroup,
          )) {
            const box = new THREE.Box3().setFromObject(group),
              reach = Math.max(
                Math.abs(box.min.x),
                Math.abs(box.max.x),
                Math.abs(box.min.y),
                Math.abs(box.max.y),
              );
            if (group.userData.kind === "river")
              assert.ok(
                reach < inner,
                `${label}: a ${group.userData.seat} river tile reaches ${reach.toFixed(3)} past the inner line at ${inner.toFixed(3)}`,
              );
            else if (["hand", "meld"].includes(group.userData.kind)) {
              // 列の牌は、外側の線の四角の外にある（どれかの向きで線より外）。
              const outside =
                box.min.x > outer ||
                box.max.x < -outer ||
                box.min.y > outer ||
                box.max.y < -outer;
              assert.ok(
                outside,
                `${label}: a ${group.userData.seat} ${group.userData.kind} tile crosses the outer line at ${outer.toFixed(3)}`,
              );
            }
          }
        }
      } finally {
        fixture.dispose();
      }
    }
});

test("on narrow landscape tables the side rows leave room beside their middles for the shortened side name tags, and wide tables keep their size", () => {
  const fixture = makeTileProjectionFixture(playerRowSpan([]));
  try {
    for (const [width, height, mode, sidebar] of SCREEN_SIZES.filter(
      ([, , mode]) => mode === "desktop",
    )) {
      const form = formOf(mode, sidebar),
        sides = {
          left: 0,
          right: 0,
          tag: 100 * uiScale({ width, height }, form),
        },
        label = `${width}x${height} ${form}`;
      fixture.fit(width, height, mode, sidebar);
      const free = fixture.table.camera.position.clone();
      fixture.fit(width, height, mode, sidebar, sides);
      buildFrame(fixture, mode, [[], [], [], []], 0, -1, true, false);
      // 上家と下家の手牌の真ん中の牌の、画面の上の矩形。
      const middle = (seat) => {
        const tiles = fixture.table.pieces.children.filter(
          (g) =>
            g.isGroup && g.userData.kind === "hand" && g.userData.seat === seat,
        );
        return screenBounds(
          [tiles[Math.floor(tiles.length / 2)]],
          fixture.table.camera,
          width,
          height,
        );
      };
      const west = middle("west"),
        east = middle("east");
      assert.ok(
        west.x >= sides.tag - 2,
        `${label}: ${west.x.toFixed(1)}px lie left of the west row for a ${sides.tag.toFixed(1)}px tag`,
      );
      assert.ok(
        width - east.x - east.w >= sides.tag - 2,
        `${label}: ${(width - east.x - east.w).toFixed(1)}px lie right of the east row for a ${sides.tag.toFixed(1)}px tag`,
      );
      if (width >= 1366)
        assert.ok(
          fixture.table.camera.position.distanceTo(free) < EPSILON,
          `${label}: the table changes its size although the tags have room`,
        );
    }
  } finally {
    fixture.dispose();
  }
});

test("a landscape-oriented table is a square with two tile depths of felt beyond the other players' rows, the Sidebar table fills the bottom of the screen and, in the Modern style, the table tiles and the bar stay clear of the candidate column", () => {
  const fixture = makeTileProjectionFixture();
  try {
    for (const [width, height, mode, sidebar] of [
      ...SCREEN_SIZES.filter(([, , mode]) => mode === "desktop"),
      ...[
        [2560, 1080],
        [1280, 1024],
        [1280, 1200],
        [1000, 1100],
        [900, 1400],
      ].flatMap((size) => [
        [...size, "desktop", false],
        [...size, "desktop", true],
      ]),
    ]) {
      const controls = fixture.fit(width, height, mode, sidebar);
      const { feltSurface, tableFrame, camera } = fixture.table;
      // 卓面は卓の中心に置いた正方形で、枠も同じ倍率で広がる。
      assert.equal(feltSurface.scale.x, feltSurface.scale.y);
      assert.equal(tableFrame.scale.x, feltSurface.scale.x);
      assert.equal(tableFrame.scale.y, feltSurface.scale.x);
      assert.deepEqual(feltSurface.position.toArray().slice(0, 2), [0, 0]);
      const half = (FELT_SIZE / 2) * feltSurface.scale.x,
        inner = half - FELT_CORNER * feltSurface.scale.x;
      // 他家の列の外の端から、奥の辺も左右の辺も、牌 2 枚の奥行きの卓面がある。
      const d = tableDimensions("desktop");
      assert.ok(
        half - (d.opponentRadius + (2 / 3) * d.opponentScale) >=
          2 * (4 / 3) * d.opponentScale - EPSILON,
        `${width}x${height}: a row of the other players comes close to the rim`,
      );
      // Modern の卓は牌の周りだけで、画面の下の角までは広げない。
      if (!sidebar) {
        assert.ok(
          Math.abs(
            half -
              (d.opponentRadius +
                (2 / 3) * d.opponentScale +
                2 * (4 / 3) * d.opponentScale),
          ) < EPSILON,
          `${width}x${height}: the Modern table is wider than its rows need`,
        );
      }
      // Sidebar では、画面の下の左右の角に映る卓の上の点が、角の丸い卓面の中にある。
      for (const x of sidebar ? [-1, 1] : []) {
        const ray = new THREE.Vector3(x, -1, 0.5)
          .unproject(camera)
          .sub(camera.position);
        const t = -camera.position.z / ray.z;
        const px = Math.abs(camera.position.x + ray.x * t),
          py = Math.abs(camera.position.y + ray.y * t);
        assert.ok(
          px <= half + EPSILON &&
            py <= half + EPSILON &&
            (px <= inner ||
              py <= inner ||
              Math.hypot(px - inner, py - inner) <= half - inner + EPSILON),
          `${width}x${height}: a bottom corner of the screen shows no felt`,
        );
      }
      // 手前の枠は画面の下に隠れる。画面に映る卓面の奥行きが幅より大きくなる画面では、卓面の手前の辺が
      // ちょうど画面の下の辺に来るまで卓を広げてある。
      if (sidebar)
        assert.ok(
          projectPoint(new THREE.Vector3(0, -half, 0), camera, width, height)
            .y >=
            height - EPSILON,
          `${width}x${height}: the near edge of the felt is on screen`,
        );
      if (sidebar) continue;
      const scale = uiScale({ width, height }, "modern"),
        candidatesRight = CANDIDATE_COLUMN_RIGHT * scale,
        side = MODERN_SIDE * scale;
      // 操作バーは、卓の左右に空ける幅の間で、画面の中にある。
      assert.ok(
        controls.x >= side - EPSILON &&
          controls.x + controls.w <= width - side + EPSILON &&
          controls.y + controls.h <= height + EPSILON,
        `${width}x${height}: the bar leaves the room between the candidate column and its mirror`,
      );
      // 手前の手牌と副露の列は、操作バーの上で終わる。
      const row = screenBounds(
        [fixture.composition.handEnvelope],
        fixture.table.handCamera,
        width,
        height,
      );
      assert.ok(
        row.y + row.h <= controls.y + EPSILON,
        `${width}x${height}: the bar covers the foreground row`,
      );
      // 対局でいちばん長い列が長くても、手前の手牌と副露の列は候補欄に入らず、画面の右の端の手前で終わる。
      assert.ok(
        row.x >= side - EPSILON && row.x + row.w <= width + EPSILON,
        `${width}x${height}: the foreground row enters the AI candidate column`,
      );
      for (const melds of [
        [],
        Array.from({ length: 4 }, () => makeMeld("DAIMINKAN", 3)),
      ]) {
        buildFrame(
          fixture,
          mode,
          Array.from({ length: 4 }, () => melds),
          0,
          0,
          true,
          false,
        );
        for (const group of fixture.table.pieces.children.filter(
          (g) => g.isGroup,
        ))
          assert.ok(
            screenBounds([group], camera, width, height).x >= candidatesRight,
            `${width}x${height}: a table tile enters the AI candidate column`,
          );
      }
    }
  } finally {
    fixture.dispose();
  }
});

test("the rail and its trim line close around the felt as rings, level across the corners and with no base showing past the rail", () => {
  const resources = createResources(),
    material = () =>
      resources.keep(new THREE.MeshBasicMaterial({ side: THREE.DoubleSide })),
    rim = createTableRim(resources, {
      rail: material(),
      trim: material(),
      black: material(),
    });
  try {
    rim.updateWorldMatrix(true, true);
    const raycaster = new THREE.Raycaster(),
      // 形の頂点は単精度なので、長さはこの幅で比べる。
      slack = 1e-4;
    const firstHit = (origin, direction) => {
      raycaster.set(origin, direction);
      return raycaster.intersectObject(rim, true)[0] ?? null;
    };
    const half = FELT_SIZE / 2,
      inner = half - FELT_CORNER;
    const onFelt = ({ x, y }) => {
      const px = Math.abs(x),
        py = Math.abs(y);
      return (
        px <= half &&
        py <= half &&
        (px <= inner ||
          py <= inner ||
          Math.hypot(px - inner, py - inner) <= FELT_CORNER)
      );
    };
    // 卓の中心から水平にどの向きへ進んでも、縁の穴の壁と細い線に当たる。当たる所は、辺の真ん中の壁より外へ出ず、
    // 卓面の上にも掛からない。
    for (const [ring, name] of [
      [TABLE_RAIL, "rail"],
      [TABLE_TRIM, "trim line"],
    ])
      for (let degree = 0; degree < 360; degree += 0.5) {
        const angle = (degree * Math.PI) / 180,
          hit = firstHit(
            new THREE.Vector3(0, 0, ring.z + ring.depth / 2),
            new THREE.Vector3(Math.cos(angle), Math.sin(angle), 0),
          );
        assert.ok(hit, `the ${name} is open at ${degree} degrees`);
        const reach = Math.max(Math.abs(hit.point.x), Math.abs(hit.point.y));
        assert.ok(
          reach <= ring.hole / 2 + slack,
          `the ${name} opens outward at ${degree} degrees`,
        );
        assert.ok(
          !onFelt(hit.point),
          `the ${name} covers the felt at ${degree} degrees`,
        );
      }
    const down = new THREE.Vector3(0, 0, -1),
      top = TABLE_RAIL.z + TABLE_RAIL.depth,
      // 縁の帯の真ん中を通る正方形の、中心から辺までの長さ。
      middle = (TABLE_RAIL.size + TABLE_RAIL.hole) / 4;
    // 真上から見ると、縁の上の面は、帯の真ん中を 1 周たどっても角でも同じ高さでつながっている。
    for (let along = -middle; along <= middle + slack; along += middle / 64)
      for (const [x, y] of [
        [along, -middle],
        [along, middle],
        [-middle, along],
        [middle, along],
      ]) {
        const hit = firstHit(new THREE.Vector3(x, y, 10), down);
        assert.ok(
          hit && Math.abs(hit.point.z - top) < slack,
          `the top of the rail is broken at ${x}, ${y}`,
        );
      }
    // 4 つの角のどこを真上から見ても、縁の穴より外に、縁より低い土台は見えない。
    const from = TABLE_RAIL.hole / 2 + TABLE_RAIL.bevel + 0.01,
      to = TABLE_RAIL.size / 2 + 0.2;
    for (const sx of [-1, 1])
      for (const sy of [-1, 1])
        for (let x = from; x < to; x += 0.06)
          for (let y = from; y < to; y += 0.06) {
            const hit = firstHit(new THREE.Vector3(sx * x, sy * y, 10), down);
            assert.ok(
              !hit || hit.point.z >= top - TABLE_RAIL.bevel - slack,
              `the base shows past the rail at ${sx * x}, ${sy * y}`,
            );
          }
  } finally {
    resources.dispose();
  }
});

test("between the felt and the trim line only the black bed shows, with no other face at its height", () => {
  const resources = createResources(),
    material = () =>
      resources.keep(new THREE.MeshBasicMaterial({ side: THREE.DoubleSide })),
    black = material(),
    rim = createTableRim(resources, {
      rail: material(),
      trim: material(),
      black,
    });
  try {
    rim.updateWorldMatrix(true, true);
    const raycaster = new THREE.Raycaster(),
      down = new THREE.Vector3(0, 0, -1),
      // 卓面のふちと細い線の真ん中を通る正方形の、中心から辺までの長さ。
      seam = (FELT_SIZE + TABLE_TRIM.hole) / 4,
      // 辺のまっすぐな所の、真ん中から端までの長さ。
      straight = FELT_SIZE / 2 - FELT_CORNER;
    for (let along = -straight; along <= straight; along += straight / 8)
      for (const [x, y] of [
        [along, -seam],
        [along, seam],
        [-seam, along],
        [seam, along],
      ]) {
        raycaster.set(new THREE.Vector3(x, y, 10), down);
        const [bed, below] = raycaster.intersectObject(rim, true);
        assert.ok(
          bed?.object.material === black,
          `something other than the black bed shows at ${x}, ${y}`,
        );
        // 同じ高さに別の面があると、どちらが映るかが画素ごとに変わってちらつく。
        assert.ok(
          !below || bed.point.z - below.point.z >= 0.03,
          `another face lies at the height of the black bed at ${x}, ${y}`,
        );
      }
  } finally {
    resources.dispose();
  }
});
