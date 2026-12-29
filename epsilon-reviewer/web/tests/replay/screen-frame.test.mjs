import assert from "node:assert/strict";
import test from "node:test";
import {
  DESKTOP_ASPECT,
  screenForm,
  screenFrame,
  uiScale,
} from "../../src/replay/layout/screenForm.ts";

test("a desktop screen lays the table out in the largest 16:9 frame, at the bottom and centred", () => {
  const cases = [
    [1920, 1080, { width: 1920, height: 1080, left: 0, right: 0, top: 0 }],
    [1920, 936, { width: 1664, height: 936, left: 128, right: 128, top: 0 }],
    [1921, 936, { width: 1664, height: 936, left: 128, right: 129, top: 0 }],
    [1366, 768, { width: 1365, height: 768, left: 0, right: 1, top: 0 }],
    [1536, 730, { width: 1298, height: 730, left: 119, right: 119, top: 0 }],
    [2560, 1080, { width: 1920, height: 1080, left: 320, right: 320, top: 0 }],
    [1280, 1200, { width: 1280, height: 720, left: 0, right: 0, top: 480 }],
    [1000, 1100, { width: 1000, height: 563, left: 0, right: 0, top: 537 }],
    [900, 1400, { width: 900, height: 506, left: 0, right: 0, top: 894 }],
  ];
  for (const [width, height, expected] of cases)
    for (const style of ["sidebar", "modern"]) {
      const viewport = { width, height };
      const form = screenForm(viewport, style);
      assert.equal(form, style, `${width}x${height}`);
      const frame = screenFrame(viewport, form);
      assert.deepEqual(frame, expected, `${width}x${height} ${style}`);
      // 枠と余りを合わせると画面になり、枠の縦横の比は丸めの 1 px の中で 16:9。
      assert.equal(frame.left + frame.width + frame.right, width);
      assert.equal(frame.top + frame.height, height);
      assert.ok(
        Math.abs(frame.width - frame.height * DESKTOP_ASPECT) <= 1 ||
          Math.abs(frame.height - frame.width / DESKTOP_ASPECT) <= 1,
        `${width}x${height}: the frame is not 16:9`,
      );
    }
  // 縦横の比が違う画面でも、同じ大きさの枠なら部品の縮尺は同じ。
  assert.equal(
    uiScale(screenFrame({ width: 2560, height: 1080 }, "modern"), "modern"),
    uiScale(screenFrame({ width: 1920, height: 1080 }, "modern"), "modern"),
  );
  assert.equal(uiScale({ width: 1440, height: 810 }, "sidebar"), 1);
  // 縦の形では、部品と間隔を縮尺で変えない。
  assert.equal(uiScale({ width: 390, height: 844 }, "portrait"), 1);
});

test("a screen lower than the smallest scaled frame keeps its frame as wide as that frame, and a narrow one stays 16:9", () => {
  for (const [width, height, expected] of [
    [932, 430, { width: 922, height: 430, left: 5, right: 5, top: 0 }],
    [844, 390, { width: 844, height: 390, left: 0, right: 0, top: 0 }],
    [740, 360, { width: 740, height: 360, left: 0, right: 0, top: 0 }],
    [667, 375, { width: 667, height: 375, left: 0, right: 0, top: 0 }],
    [1600, 400, { width: 922, height: 400, left: 339, right: 339, top: 0 }],
    [800, 600, { width: 800, height: 450, left: 0, right: 0, top: 150 }],
    [1024, 600, { width: 1024, height: 576, left: 0, right: 0, top: 24 }],
  ])
    for (const style of ["sidebar", "modern"])
      assert.deepEqual(
        screenFrame({ width, height }, style),
        expected,
        `${width}x${height} ${style}`,
      );
});

test("a phone held upright uses the whole screen as its frame", () => {
  for (const [width, height] of [
    [390, 844],
    [360, 640],
  ])
    for (const style of ["sidebar", "modern"]) {
      const viewport = { width, height };
      const form = screenForm(viewport, style);
      assert.equal(form, style === "sidebar" ? "portraitSidebar" : "portrait");
      assert.deepEqual(screenFrame(viewport, form), {
        width,
        height,
        left: 0,
        right: 0,
        top: 0,
      });
    }
});
