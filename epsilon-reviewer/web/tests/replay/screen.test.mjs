import assert from "node:assert/strict";
import test from "node:test";
import { layoutScreen } from "../../src/replay/layout/screen.ts";

const screen = (width, height, style) => layoutScreen({ width, height }, style);

test("only a tall narrow screen is laid out in portrait, and a phone held sideways is a small desktop", () => {
  const form = (width, height) => {
    const { layout, small } = screen(width, height, "overlay");
    return small ? `small ${layout}` : layout;
  };
  assert.deepEqual(
    [
      [1920, 1080],
      [1024, 1366],
      [680, 1000],
      [681, 1000],
      [844, 390],
      [600, 500],
    ].map((size) => form(...size)),
    [
      "desktop",
      "desktop",
      "portrait",
      "small desktop",
      "small desktop",
      "small desktop",
    ],
  );
});

test("the frame is the largest 16:9 box at the bottom of the screen, and a low screen keeps its width", () => {
  const frame = (width, height) => screen(width, height, "overlay").frame;
  assert.deepEqual(frame(1920, 1080), {
    width: 1920,
    height: 1080,
    left: 0,
    right: 0,
    top: 0,
  });
  assert.deepEqual(frame(1440, 1000), {
    width: 1440,
    height: 810,
    left: 0,
    right: 0,
    top: 190,
  });
  assert.deepEqual(frame(2201, 900), {
    width: 1600,
    height: 900,
    left: 300,
    right: 301,
    top: 0,
  });
  // 横に持った電話では、部品の縮尺が下限になる枠の幅まで広げる。
  assert.deepEqual(frame(1000, 390), {
    width: 922,
    height: 390,
    left: 39,
    right: 39,
    top: 0,
  });
  assert.deepEqual(frame(390, 844), {
    width: 390,
    height: 844,
    left: 0,
    right: 0,
    top: 0,
  });
});

test("the Sidebar column scales with the frame and leaves a phone's table wider than it is tall", () => {
  assert.equal(screen(1440, 810, "sidebar").sidebar, 340);
  assert.equal(screen(1440, 810, "overlay").sidebar, 0);
  assert.equal(screen(390, 844, "sidebar").sidebar, 0);
  for (const [width, height] of [
    [844, 390],
    [667, 375],
    [932, 430],
  ]) {
    const { frame, sidebar } = screen(width, height, "sidebar");
    assert.ok(sidebar >= 240 && frame.width - sidebar > frame.height);
  }
});

test("the what-if controls open over the table while there is room and move beside or below it otherwise", () => {
  const place = (width, height, style) => {
    const { scenario, scenarioPanel } = screen(width, height, style);
    assert.equal(scenarioPanel !== null, scenario.startsWith("table"));
    return scenario;
  };
  assert.deepEqual(
    [
      [1920, 1080],
      [1024, 600],
      [844, 390],
      [390, 844],
    ].flatMap((size) =>
      ["sidebar", "overlay"].map((style) => place(...size, style)),
    ),
    ["table", "table", "bar", "table", "bar", "tableSmall", "head", "head"],
  );
});
