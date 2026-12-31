import assert from "node:assert/strict";
import test from "node:test";
import { framingOf } from "../../../src/replay/table/renderer/camera/framing.ts";
import {
  LYING_TILE,
  rowBox,
  STANDING_TILE,
} from "../../../src/replay/table/renderer/camera/rowView.ts";
import {
  drawWidened,
  meets,
  onPlane,
  screenRect,
  toScreen,
} from "../../../src/replay/table/renderer/camera/view.ts";
import {
  DIMENSIONS,
  OPPONENT_SLOTS,
} from "../../../src/replay/table/renderer/geometry/dimensions.ts";
import { TILE_BASE_Z } from "../../../src/replay/table/renderer/geometry/metrics.ts";
import {
  ownHandX,
  placeOpponentRow,
  placeOwnMelds,
} from "../../../src/replay/table/renderer/geometry/rows.ts";
import { compose, MELD_ROWS, SCREENS, SPAN } from "./scenes.mjs";

/** 他家の列の両端の牌が映る矩形。副露のある列の右の端は、寝かせた牌。 */
function rowEnds(view, slots, opponents, melds) {
  return OPPONENT_SLOTS.flatMap((slot) => {
    const { left, right, tile } = placeOpponentRow(
      melds,
      slots[slot],
      opponents,
    );
    return [
      rowBox(slot, opponents, [left, left + tile], STANDING_TILE),
      rowBox(
        slot,
        opponents,
        [right - tile, right],
        melds.length > 0 ? LYING_TILE : STANDING_TILE,
      ),
    ].map((box) => screenRect(view, box));
  });
}

for (const view of SCREENS)
  test(`the table, the hand and the bar share the screen without overlapping: ${view.name}`, () => {
    const { composition, table, playbackHeight } = compose(view),
      { width, height } = view,
      { layout, style, scale, frame } = view.screen,
      { hand, hud, slots, playbackTop } = composition,
      { opponents } = DIMENSIONS[layout];
    for (const melds of [MELD_ROWS[0], MELD_ROWS[4]])
      for (const tile of rowEnds(table, slots, opponents, melds)) {
        assert.ok(tile.x >= -0.5 && tile.x + tile.w <= width + 0.5);
        assert.ok(tile.y >= 0 && tile.y + tile.h <= hand.y);
        assert.equal(meets(tile, hud, 0), false, "a tile lies under the dora");
      }
    assert.ok(hand.x >= 0 && hand.x + hand.w <= width + 0.5);
    assert.ok(hand.y + hand.h <= height);
    assert.ok(hand.start > hand.x);
    if (layout === "desktop")
      assert.equal(
        hud.y + frame.top,
        framingOf(view.screen).hudTop * scale,
        "the dora stays at the top of the screen",
      );
    if (layout === "desktop" && style === "overlay") {
      assert.ok(playbackTop >= hand.y + hand.h);
      assert.ok(playbackTop + playbackHeight <= height);
    }
    if (layout === "portrait")
      assert.ok(composition.reviewTop >= hand.y + hand.h);
  });

test("the viewer's melds never cover the standing hand", () => {
  for (const view of SCREENS)
    for (const melds of MELD_ROWS.slice(1)) {
      const { composition, table, hand } = compose(view),
        { opponents } = DIMENSIONS[view.screen.layout],
        own = placeOwnMelds(melds, opponents, composition.handLine, SPAN),
        left = Math.min(...own.melds.map(({ x }) => x)) - own.tile / 2,
        // 手牌の、ツモ牌の入る所の右の端。
        drawn = ownHandX(13 - 3 * melds.length, true, SPAN) + 1 / 2;
      assert.ok(
        toScreen(table, left, composition.handLine.line, TILE_BASE_Z).x >
          toScreen(hand, drawn, 0, TILE_BASE_Z).x,
        `${view.name}: ${melds.length} melds`,
      );
    }
});

test("the cameras are fitted again only for a new screen, and fitting never adds up", () => {
  const { fit, composition, table } = compose(SCREENS[0]),
    projection = table.camera.projectionMatrix.clone();
  assert.equal(fit(), composition);
  const smaller = fit({ width: 900, height: 700 });
  assert.notDeepEqual(smaller, composition);
  assert.deepEqual(fit(), composition);
  assert.ok(table.camera.projectionMatrix.equals(projection));
});

test("drawing past the frame keeps the picture inside it, and the frame's projection returns", () => {
  const { table } = compose(SCREENS[3]),
    { camera, width, height } = table,
    points = [
      [0, 0, 0],
      [-11, -9, 0.6],
      [12, 7, 0.085],
      [25, 20, 2],
    ],
    framed = points.map((point) => toScreen(table, ...point)),
    projection = camera.projectionMatrix.clone(),
    bleed = { left: 320, right: 40, top: 75 };
  let drawn = 0;
  drawWidened(table, bleed, () => {
    drawn++;
    const canvas = {
      camera,
      width: width + bleed.left + bleed.right,
      height: height + bleed.top,
    };
    for (const [i, point] of points.entries()) {
      const { x, y } = toScreen(canvas, ...point);
      assert.ok(Math.abs(x - bleed.left - framed[i].x) < 1e-6);
      assert.ok(Math.abs(y - bleed.top - framed[i].y) < 1e-6);
    }
    const spot = toScreen(canvas, 3, -2, 0),
      back = onPlane(canvas, spot, 0);
    assert.ok(Math.abs(back.x - 3) < 1e-6 && Math.abs(back.y + 2) < 1e-6);
  });
  assert.equal(drawn, 1);
  assert.ok(camera.projectionMatrix.equals(projection));
});
