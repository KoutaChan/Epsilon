import assert from "node:assert/strict";
import test from "node:test";
import { MeshBasicMaterial, Vector3 } from "three";
import { FRAMINGS } from "../../../src/replay/table/renderer/camera/framing.ts";
import { createCompositionFitter } from "../../../src/replay/table/renderer/camera/composition.ts";
import { toScreen } from "../../../src/replay/table/renderer/camera/view.ts";
import { DIMENSIONS } from "../../../src/replay/table/renderer/geometry/dimensions.ts";
import { TILE_DEPTH } from "../../../src/replay/table/renderer/geometry/metrics.ts";
import { createTableScene } from "../../../src/replay/table/renderer/scene/tableScene.ts";
import { tableTargets } from "../../../src/replay/table/renderer/targets.ts";
import { createTileLayer } from "../../../src/replay/table/renderer/tiles/tileLayer.ts";
import { player } from "../fixtures.mjs";
import { river, SCREENS, SPAN, tableState } from "./scenes.mjs";

// 模様や表示の絵は描かない。描いた物が要らない試験なので、canvas は呼び出しを受けるだけにする。
const context = new Proxy(
  {
    createImageData: (width, height) => ({
      data: new Uint8ClampedArray(4 * width * height),
    }),
  },
  { get: (own, key) => own[key] ?? (() => {}), set: () => true },
);
globalThis.document = { createElement: () => ({ getContext: () => context }) };

/** 画面 screen の卓に、局面の牌を置く。 */
function open(screen = SCREENS[0]) {
  const scene = createTableScene(1),
    { width, height, form, uiScale } = screen,
    composition = createCompositionFitter(
      scene.table.camera,
      scene.hand.camera,
      SPAN,
    ).fit({
      width,
      height,
      form,
      uiScale,
      playbackHeight: 52 * uiScale,
      hud: null,
      sides: { left: 0, right: 0, tag: 0 },
    }),
    face = new MeshBasicMaterial(),
    layer = createTileLayer(scene, { get: () => face }, SPAN);
  scene.shape(DIMENSIONS.desktop, FRAMINGS[form].surface, 1);
  const table = { camera: scene.table.camera, width, height },
    hand = { camera: scene.hand.camera, width, height };
  return {
    scene,
    table,
    hand,
    update: (snapshot, fields = {}) =>
      layer.update(
        {
          snapshot,
          event: { eventType: "none", actor: -1 },
          viewSeat: 0,
          reveal: true,
          animateDraw: true,
          form,
          ...fields,
        },
        composition,
      ),
    targets: (placed, viewSeat = 0, seats = 4) =>
      tableTargets(table, hand, placed, scene.display.screen, viewSeat, seats),
  };
}

const tilesOf = ({ river }, seat) =>
  river.filter((piece) => piece.seat === seat).map(({ tile }) => tile);

test("only the seats whose tiles changed are built again", () => {
  const { update } = open(),
    before = tableState({}),
    first = update(before);
  assert.equal(first.rebuilt, true);
  assert.equal(first.river.length, 4 * 18);
  assert.equal(update(before).rebuilt, false);

  const players = [...before.players];
  players[2] = { ...players[2], river: river(19, 4) };
  const second = update({ ...before, players });
  assert.equal(second.rebuilt, true);
  for (const seat of [0, 1, 3])
    assert.deepEqual(tilesOf(second, seat), tilesOf(first, seat));
  assert.equal(tilesOf(second, 2).length, 19);
  assert.ok(tilesOf(first, 2).every((tile) => tile.parent.parent === null));
});

test("a tile that was just drawn arrives from its lifted place, and only for the seat that drew it", () => {
  const drawn = tableState({ 0: { draw: "5p" }, 1: { draw: "5p" } }),
    draw = (actor, fields) =>
      open().update(drawn, { event: { eventType: "tsumo", actor }, ...fields });
  for (const actor of [0, 1]) {
    const { arrival } = draw(actor);
    assert.notEqual(arrival, null);
  }
  assert.equal(draw(2).arrival, null);
  assert.equal(draw(0, { animateDraw: false }).arrival, null);

  const { arrival, hand } = draw(0),
    { tile, index } = hand.at(-1),
    placed = tile.position.y;
  assert.equal(index, 13);
  arrival(1);
  assert.ok(tile.position.y < placed);
  arrival(0);
  assert.equal(tile.position.y, placed);
});

/** 点が、時計回りに並ぶ凸の多角形の中にあるか。 */
const inside = (points, { x, y }) =>
  points.every(([ax, ay], i) => {
    const [bx, by] = points[(i + 1) % points.length];
    return (bx - ax) * (y - ay) - (by - ay) * (x - ax) >= 0;
  });

test("a target covers the face of its own tile, and the nearer tile's target lies above", () => {
  for (const screen of [SCREENS[0], SCREENS[4], SCREENS[8]]) {
    const { table, hand, update, targets } = open(screen),
      placed = update(tableState({ 0: { draw: "5p" } })),
      { rivers, hands, scores } = targets(placed);
    assert.equal(rivers.length, placed.river.length);
    assert.deepEqual(
      hands.map(({ index }) => index).sort((a, b) => a - b),
      [...Array(14).keys()],
    );
    assert.deepEqual(
      scores.map(({ seat }) => seat),
      [0, 1, 2, 3],
    );
    /** いちばん上に重なる当たり判定が、その牌のものか。 */
    const picks = (view, list, piece, same) => {
      const face = piece.tile.children[0].localToWorld(
          new Vector3(0, 0, TILE_DEPTH),
        ),
        spot = toScreen(view, face.x, face.y, face.z),
        top = list.findLast(({ points }) => inside(points, spot));
      assert.ok(top && same(top), screen.name);
    };
    for (const piece of placed.river)
      picks(
        table,
        rivers,
        piece,
        ({ seat, index }) => seat === piece.seat && index === piece.index,
      );
    for (const piece of placed.hand)
      picks(hand, hands, piece, ({ index }) => index === piece.index);
  }
});

test("three players leave the opposite side of the table empty", () => {
  const { scene, update, targets } = open(),
    placed = update(tableState({ 1: { nuki: 2 }, 2: { river: river(3) } }, 3), {
      viewSeat: 1,
    }),
    { scores } = targets(placed, 1, 3);
  assert.deepEqual(
    scores.map(({ seat }) => seat),
    [1, 2, 0],
  );
  assert.equal(tilesOf(placed, 2).length, 3);
  // 見ている席の抜いた北は、河の牌とは別に卓に置く。
  const own = tilesOf(placed, 1)[0].parent;
  assert.equal(own.children.length, 18 + 2);
  assert.ok(scene.table.scene.children.includes(own));
});

test("a hidden hand shows only backs, and the viewer's own hand stays open", () => {
  const { scene, update } = open(),
    placed = update(
      { ...tableState({}), players: Array(4).fill(player({ hand: ["1m"] })) },
      { reveal: false },
    );
  const glyphs = (group) => {
    let count = 0;
    group.traverse((part) => {
      if (
        part.material instanceof MeshBasicMaterial &&
        part.material.map === null
      )
        count++;
    });
    return count;
  };
  assert.equal(placed.hand.length, 1);
  assert.equal(glyphs(scene.hand.scene), 1);
  assert.equal(
    scene.table.scene.children.filter((group) => glyphs(group) > 0).length,
    0,
  );
});
