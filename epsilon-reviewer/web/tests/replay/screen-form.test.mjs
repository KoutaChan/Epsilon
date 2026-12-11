import assert from "node:assert/strict";
import test from "node:test";
import {
  BAR_WIDTHS,
  DESKTOP_REFERENCE_WIDTH,
  LAYOUT_OF,
  MINIMUM_UI_SCALE,
  MODERN_SIDE,
  REVIEW_PLACE,
  SCENARIO_PANEL,
  SMALLEST_SCALED_FRAME,
  barForm,
  isBelow,
  isPanel,
  isSmall,
  scenarioPlace,
  screenForm,
  screenFrame,
  sidebarWidth,
  uiScale,
} from "../../src/features/replay/screen/screenForm.ts";
import {
  DORA_REFERENCE_TILE,
  DORA_SPACING,
  screenAttributes,
  screenVariables,
} from "../../src/features/replay/screen/screenStyle.ts";
import { DORA_STYLE } from "./table-fixtures.mjs";

const STYLES = ["sidebar", "modern"];

/** 横に持った電話の画面の大きさと、枠の大きさ、Sidebar で卓に残る幅、Modern の操作バーの形。 */
const PHONE_LANDSCAPE = [
  { width: 667, height: 375, frame: [667, 375], table: 427, bar: "compact" },
  { width: 740, height: 360, frame: [740, 360], table: 474, bar: "full" },
  { width: 844, height: 390, frame: [844, 390], table: 564, bar: "full" },
  { width: 932, height: 430, frame: [922, 430], table: 642, bar: "full" },
];

const PC = [
  { width: 1024, height: 600 },
  { width: 1366, height: 768 },
  { width: 1920, height: 1080 },
  { width: 2560, height: 1440 },
];

const PHONE_PORTRAIT = [
  { width: 360, height: 800 },
  { width: 390, height: 844 },
  { width: 680, height: 900 },
];

test("a phone held in landscape takes the same form as a PC and only a tall narrow screen takes a portrait form, chosen by the table style", () => {
  for (const viewport of [...PHONE_LANDSCAPE, ...PC])
    for (const style of STYLES) {
      const form = screenForm(viewport, style);
      assert.equal(form, style, `${viewport.width}x${viewport.height}`);
      assert.equal(LAYOUT_OF[form], "desktop");
    }
  for (const viewport of PHONE_PORTRAIT) {
    assert.equal(screenForm(viewport, "sidebar"), "portraitSidebar");
    assert.equal(screenForm(viewport, "modern"), "portrait");
    for (const form of ["portraitSidebar", "portrait"]) {
      assert.equal(LAYOUT_OF[form], "portrait");
      assert.equal(isSmall(viewport, form), false);
      assert.equal(uiScale(viewport, form), 1);
    }
  }
  assert.equal(screenForm({ width: 681, height: 900 }, "modern"), "modern");
  assert.equal(screenForm({ width: 600, height: 600 }, "sidebar"), "sidebar");
});

test("the Sidebar style keeps the review panel beside the table on a wide screen and below it on a phone held upright, and the Modern style keeps none", () => {
  const places = {
    sidebar: ["side", "side"],
    modern: ["table", undefined],
    portraitSidebar: ["below", "below"],
    portrait: ["list", undefined],
  };
  for (const [form, [place, panel]] of Object.entries(places)) {
    assert.equal(REVIEW_PLACE[form], place, form);
    assert.equal(isPanel(REVIEW_PLACE[form]), panel !== undefined, form);
    assert.equal(
      isBelow(REVIEW_PLACE[form]),
      LAYOUT_OF[form] === "portrait",
      form,
    );
    const viewport =
      LAYOUT_OF[form] === "portrait"
        ? { width: 390, height: 844 }
        : { width: 1920, height: 1080 };
    assert.equal(
      screenAttributes({ form, frame: screenFrame(viewport, form) })[
        "data-panel"
      ],
      panel,
      form,
    );
  }
});

test("the what-if controls open at the top right of the table, in a row of the Sidebar column where the panel no longer shrinks with the table and at the head of the list on a phone held upright", () => {
  const placeOf = (viewport, style) =>
    scenarioPlace(screenFrame(viewport, style), style);
  for (const viewport of PC) {
    const label = `${viewport.width}x${viewport.height}`;
    // Sidebar では、欄の中の縮尺が下限になる枠（1024×600）なら、卓の右の欄の中の 1 行にする。
    assert.equal(
      placeOf(viewport, "sidebar"),
      viewport.width === 1024 ? "bar" : "table",
      label,
    );
    assert.equal(placeOf(viewport, "modern"), "table", label);
  }
  // 欄の中の縮尺が下限になるのは、枠の幅が 1440 × 下限より狭いとき。
  const floor = Math.ceil(
    SCENARIO_PANEL.minimumScale * DESKTOP_REFERENCE_WIDTH,
  );
  assert.equal(placeOf({ width: floor - 1, height: 720 }, "sidebar"), "bar");
  assert.equal(placeOf({ width: floor, height: 720 }, "sidebar"), "table");
  // 横に持った電話では、Sidebar は卓の右の欄の中の 1 行に、Modern は卓の右上の小さい欄にする。
  for (const viewport of PHONE_LANDSCAPE) {
    const label = `${viewport.width}x${viewport.height}`;
    assert.equal(placeOf(viewport, "sidebar"), "bar", label);
    assert.equal(placeOf(viewport, "modern"), "tableSmall", label);
  }
  for (const viewport of PHONE_PORTRAIT)
    for (const form of ["portraitSidebar", "portrait"])
      assert.equal(scenarioPlace(viewport, form), "head", form);
});

test("the frame of a low screen widens past 16:9 up to the smallest scaled frame and its parts stop shrinking at the floor", () => {
  assert.deepEqual(SMALLEST_SCALED_FRAME, { width: 922, height: 519 });
  for (const viewport of PHONE_LANDSCAPE)
    for (const style of STYLES) {
      const frame = screenFrame(viewport, style),
        label = `${viewport.width}x${viewport.height}`;
      assert.deepEqual([frame.width, frame.height], viewport.frame, label);
      assert.equal(frame.left + frame.width + frame.right, viewport.width);
      assert.equal(frame.top, 0, label);
      assert.equal(isSmall(frame, style), true, label);
      assert.ok(
        Math.abs(uiScale(frame, style) - MINIMUM_UI_SCALE) < 1e-3,
        label,
      );
    }
  for (const viewport of PC)
    for (const style of STYLES) {
      const frame = screenFrame(viewport, style);
      assert.equal(isSmall(frame, style), false);
      assert.equal(
        uiScale(frame, style),
        frame.width / DESKTOP_REFERENCE_WIDTH,
      );
    }
});

test("the Sidebar column keeps its scaled width on a PC and leaves a table wider than it is tall on a phone held in landscape", () => {
  for (const viewport of PC) {
    const frame = screenFrame(viewport, "sidebar");
    assert.equal(
      sidebarWidth(frame),
      Math.max(280, 340 * uiScale(frame, "sidebar")),
    );
  }
  for (const viewport of PHONE_LANDSCAPE) {
    const { width, height, table } = viewport,
      frame = screenFrame(viewport, "sidebar"),
      column = sidebarWidth(frame);
    assert.equal(Math.round(frame.width - column), table, `${width}x${height}`);
    assert.ok(frame.width - column > height, `${width}x${height}`);
    assert.ok(column <= 280 && column >= 240, `${width}x${height}: ${column}`);
  }
});

test("the Modern bar takes the widest form that fits between the candidate column and its mirror", () => {
  for (const viewport of PC)
    assert.equal(barForm(screenFrame(viewport, "modern")), "full");
  for (const viewport of PHONE_LANDSCAPE) {
    const { width, height, bar } = viewport,
      frame = screenFrame(viewport, "modern"),
      scale = uiScale(frame, "modern");
    assert.equal(barForm(frame), bar, `${width}x${height}`);
    assert.ok(
      BAR_WIDTHS[bar] * scale <= frame.width - 2 * MODERN_SIDE * scale,
      `${width}x${height}: the ${bar} bar is wider than the room`,
    );
  }
});

test("the dora display keeps its depth and spacing for wide tiles, scales them with narrow tiles and is as wide as its tiles and spacing", () => {
  assert.equal(4 * DORA_STYLE.gap + 2 * DORA_STYLE.side, DORA_SPACING);
  for (const [width, height] of [
    [2560, 1440],
    [1920, 1080],
    [1366, 768],
    [1024, 600],
    [932, 430],
    [844, 390],
    [667, 375],
    [430, 932],
    [360, 640],
  ])
    for (const style of ["sidebar", "modern"]) {
      const viewport = { width, height },
        form = screenForm(viewport, style),
        variables = screenVariables({
          form,
          frame: screenFrame(viewport, form),
        });
      const tile = parseFloat(variables["--em-dora-tile"]),
        unit = Number(variables["--em-dora-unit"]),
        label = `${width}x${height} ${form}`;
      assert.equal(unit, Math.min(1, tile / DORA_REFERENCE_TILE), label);
      // PC の大きさでは、厚み・影・間隔は今までの px のまま。
      if (width >= 1366) assert.equal(unit, 1, label);
      assert.ok(
        Math.abs(
          parseFloat(variables["--em-dora-width"]) -
            (5 * tile + DORA_SPACING * unit),
        ) < 1e-9,
        label,
      );
    }
});
