import test from "node:test";
import assert from "node:assert/strict";
import * as THREE from "three";
import {
  DESKTOP_ASPECT,
  screenForm,
  screenFrame,
  uiScale,
} from "../../src/features/replay/screen/screenForm.ts";
import { widenProjection } from "../../src/features/replay/table/renderer/bleed.ts";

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

test("a widened projection keeps the picture inside the frame and returns to the framed projection", () => {
  const width = 1271,
    height = 936;
  const camera = new THREE.PerspectiveCamera(50, width / height, 0.1, 160);
  camera.position.set(0, -14, 15);
  camera.lookAt(0, -1, 0);
  camera.updateMatrixWorld();
  camera.updateProjectionMatrix();
  // 卓の投影と同じく、軸をずらした投影にしておく。
  camera.projectionMatrix.elements[8] = 0.07;
  camera.projectionMatrix.elements[9] = -0.21;
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  const points = [
    [0, 0, 0],
    [-11, -9, 0.6],
    [12, 7, 0.085],
    [-30, -20, 0],
    [25, 30, 2],
  ].map(([x, y, z]) => new THREE.Vector3(x, y, z));
  const pixels = (sceneWidth, sceneHeight) =>
    points.map((point) => {
      const p = point.clone().project(camera);
      return [((p.x + 1) / 2) * sceneWidth, ((1 - p.y) / 2) * sceneHeight];
    });
  const framed = pixels(width, height);
  const projection = camera.projectionMatrix.clone(),
    inverse = camera.projectionMatrixInverse.clone();
  for (const bleed of [
    { left: 128, right: 128, top: 0 },
    { left: 128, right: 129, top: 0 },
    { left: 0, right: 0, top: 480 },
    { left: 320, right: 40, top: 75 },
  ]) {
    const restore = widenProjection(camera, width, height, bleed);
    const widened = pixels(
      width + bleed.left + bleed.right,
      height + bleed.top,
    );
    for (const [index, [x, y]] of widened.entries()) {
      assert.ok(Math.abs(x - framed[index][0] - bleed.left) < 1e-6);
      assert.ok(Math.abs(y - framed[index][1] - bleed.top) < 1e-6);
    }
    // 広げた投影の逆行列も、広げた投影に合っている。
    const identity = camera.projectionMatrix
      .clone()
      .multiply(camera.projectionMatrixInverse);
    for (const [index, value] of identity.elements.entries())
      assert.ok(Math.abs(value - (index % 5 === 0 ? 1 : 0)) < 1e-9);
    restore();
    assert.deepEqual(camera.projectionMatrix.elements, projection.elements);
    assert.deepEqual(camera.projectionMatrixInverse.elements, inverse.elements);
  }
  // 枠の外に描く分が無ければ、投影は変えない。
  widenProjection(camera, width, height, { left: 0, right: 0, top: 0 })();
  assert.deepEqual(camera.projectionMatrix.elements, projection.elements);
});
