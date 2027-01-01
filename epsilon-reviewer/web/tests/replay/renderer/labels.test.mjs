import assert from "node:assert/strict";
import test from "node:test";
import {
  SEAT_SLOTS,
  slottedSeats,
} from "../../../src/replay/document/seats.ts";
import { meets } from "../../../src/replay/table/renderer/camera/view.ts";
import { DIMENSIONS } from "../../../src/replay/table/renderer/geometry/dimensions.ts";
import { tileAreas } from "../../../src/replay/table/renderer/labels/areas.ts";
import { createLabels } from "../../../src/replay/table/renderer/labels/labels.ts";
import { settle } from "../../../src/replay/table/renderer/labels/settle.ts";
import { compose, SCREENS } from "./scenes.mjs";

test("a tag takes the nearest clear place, and the least covered one when none is clear", () => {
  const track = (offset) => ({ x: 100 + offset, y: 0, w: 20, h: 10 }),
    place = (blocked, limit = 200) =>
      settle(
        track,
        (tag) => tag,
        { inside: { x: 0, y: 0, w: 300, h: 10 }, blocked, clearance: 2 },
        1,
        limit,
      );
  assert.deepEqual(place([]), { spot: track(0), clear: true });
  // 右へは 32、左へは 12 ずらせば空く。
  assert.deepEqual(place([{ x: 110, y: 0, w: 20, h: 10 }]), {
    spot: track(-12),
    clear: true,
  });
  assert.deepEqual(
    place(
      [
        { x: 0, y: 0, w: 300, h: 5 },
        { x: 90, y: 5, w: 60, h: 5 },
      ],
      60,
    ),
    { spot: track(-30), clear: false },
  );
});

/** 大きさだけを持つ要素。中の「リーチ」の文字と名前は持たない。 */
const element = (width, height = 0) => ({
  hidden: false,
  style: {},
  offsetWidth: width,
  offsetHeight: height,
  querySelector: () => null,
  querySelectorAll: () => [],
  getBoundingClientRect: () => ({ x: 0, y: 0, width: 0, height: 0 }),
});

/** 名札に書いた CSS の位置から、卓の枠の中の矩形を読む。 */
function tagRect({ style, offsetWidth }, width) {
  const w = style.width ? parseFloat(style.width) : offsetWidth;
  return {
    x:
      style.left === "auto"
        ? width - parseFloat(style.right) - w
        : parseFloat(style.left),
    y: parseFloat(style.top),
    w,
    h: parseFloat(style.height),
  };
}

for (const seats of [4, 3])
  test(`name tags stay in the frame, off the tiles and off each other with ${seats} players`, () => {
    for (const view of SCREENS) {
      const { screen, width, height } = view,
        tagOf = Object.fromEntries(
          ["south", "east", "north", "west"].map((slot) => [
            slot,
            { current: element(90 * screen.scale) },
          ]),
        );
      tagOf.north.current.hidden = seats === 3;
      const labels = createLabels({
          board: { current: element(width, height) },
          labels: tagOf,
          controls: new Set(),
          candidates: { current: null },
        }),
        { fit, table } = compose(view),
        composition = fit({ tagRoom: labels.sideRoom(screen) });
      labels.update(table, composition, screen);
      const shown = Object.entries(tagOf).filter(
          ([, tag]) => !tag.current.hidden,
        ),
        tags = shown.map(([, tag]) => tagRect(tag.current, width)),
        areas = tileAreas(
          table,
          composition,
          DIMENSIONS[screen.layout],
          shown.map(([slot]) => slot),
        );
      for (const [i, tag] of tags.entries()) {
        const name = `${view.name}: ${shown[i][0]}`;
        // 横長の画面では、名札は枠の左右に余る幅まで出てよい。
        const { left, right } = screen.frame;
        assert.ok(tag.x >= -left && tag.x + tag.w <= width + right, name);
        assert.ok(tag.y >= 0 && tag.y + tag.h <= height, name);
        for (const other of [...areas, ...tags.slice(i + 1), composition.hud])
          assert.equal(meets(tag, other, 0), false, name);
      }
    }
  });

/** 風の印の右に名前を並べた名札。付けた幅が中身より広ければ名前の右が空き、狭ければ名前が切れる。 */
function namedTag(wind) {
  const name = {
      scrollWidth: 0,
      offsetLeft: wind,
      get offsetWidth() {
        return Math.min(name.scrollWidth, tag.offsetWidth - wind);
      },
    },
    tag = {
      ...element(0),
      get offsetWidth() {
        return tag.style.width
          ? parseFloat(tag.style.width)
          : wind + name.scrollWidth;
      },
      querySelector: (selector) =>
        selector === ".em-player-name" ? name : null,
    };
  return { tag, name };
}

test("the table keeps its size whichever seat is viewed", () => {
  globalThis.getComputedStyle = () => ({ fontSize: "17px" });
  // 長くて切る名前と、切っても残す 3 文字より短い名前が、左右の席に交互に来る。
  const names = [140, 120, 20, 30];
  for (const view of SCREENS) {
    const { screen, width, height } = view,
      tags = Object.fromEntries(SEAT_SLOTS.map((slot) => [slot, namedTag(30)])),
      labels = createLabels({
        board: { current: element(width, height) },
        labels: Object.fromEntries(
          SEAT_SLOTS.map((slot) => [slot, { current: tags[slot].tag }]),
        ),
        controls: new Set(),
        candidates: { current: null },
      }),
      { fit, table } = compose(view);
    const seen = [0, 1, 2, 3, 0].map((viewer) => {
      for (const { slot, seat } of slottedSeats(viewer, names.length))
        tags[slot].name.scrollWidth = names[seat];
      const composition = fit({ tagRoom: labels.sideRoom(screen) });
      labels.update(table, composition, screen);
      return composition;
    });
    for (const composition of seen)
      assert.ok(composition === seen[0], view.name);
  }
});
