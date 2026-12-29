import assert from "node:assert/strict";
import test from "node:test";
import {
  DIMENSIONS,
  OPPONENT_SLOTS,
  RIVER_ROW_TILES,
  RIVER_ROWS,
} from "../../../src/replay/table/renderer/geometry/dimensions.ts";
import { TILE_HEIGHT } from "../../../src/replay/table/renderer/geometry/metrics.ts";
import {
  nukiSpot,
  placeRiver,
} from "../../../src/replay/table/renderer/geometry/river.ts";
import {
  CALLED_ROW_WIDTH,
  oppositeSlot,
  placeOpponentRow,
  placeOwnMelds,
  rowWidth,
} from "../../../src/replay/table/renderer/geometry/rows.ts";
import { seatBox } from "../../../src/replay/table/renderer/geometry/seats.ts";
import { discard } from "../fixtures.mjs";
import { MELD_ROWS, river, SPAN } from "./scenes.mjs";

const EPSILON = 1e-9;

const near = (actual, expected, message) =>
  assert.ok(
    Math.abs(actual - expected) < 1e-6,
    `${message}: ${actual} instead of ${expected}`,
  );

/** 席から見た点に寝かせた牌の箱。 */
function lying(slot, { x, y, sideways = false }, tile) {
  const across = ((sideways ? TILE_HEIGHT : 1) / 2) * tile,
    deep = ((sideways ? 1 : TILE_HEIGHT) / 2) * tile;
  return seatBox(
    slot,
    [x - across + EPSILON, x + across - EPSILON],
    [y - deep + EPSILON, y + deep - EPSILON],
    [0, 1],
  );
}

/** 他家の列の、表に寝かせた手牌・ツモ牌・副露の箱。 */
function rowBoxes(slot, row, melds, radius) {
  const count = 13 - 3 * melds.length,
    hand = Array.from({ length: count + 1 }, (_, i) => ({
      x: row.handX(i, i === count),
      y: -radius,
    }));
  return [...hand, ...row.melds].map((tile) => lying(slot, tile, row.tile));
}

function assertApart(groups, message) {
  for (const [i, a] of groups.entries())
    for (const b of groups.slice(i + 1))
      for (const box of a)
        for (const other of b)
          assert.equal(box.intersectsBox(other), false, message);
}

test("a river has six tiles in its first two rows and the rest in the third, and a called riichi tile passes its turn on", () => {
  const { river: size } = DIMENSIONS.desktop,
    tiles = river(21);
  tiles[2] = discard("5p", { riichi: true, called: true });
  const placed = placeRiver(tiles, size),
    depth = (row) => -size.radius - row * size.pitchY;
  assert.deepEqual(
    placed.map(({ index }) => index),
    [...tiles.keys()].filter((index) => index !== 2),
  );
  assert.deepEqual(
    placed.map(({ y }) => y),
    placed.map((_, i) => depth(Math.min(Math.floor(i / 6), 2))),
  );
  assert.deepEqual(
    placed.filter(({ sideways }) => sideways).map(({ index }) => index),
    [3],
  );
  // 横向きの牌の後は、同じ段の終わりまで、牌の幅の 1/3 だけ先へ伸びる。
  near(placed[1].x, size.start + size.pitchX, "before the riichi tile");
  near(
    placed[3].x,
    size.start + 3 * size.pitchX + size.tile / 3,
    "after the riichi tile",
  );
  near(placed[6].x, size.start, "the next row");
  near(placed[19].x, size.start + 7 * size.pitchX, "the last tile");
});

test("the other players' rows stay in their range, keep every tile and shrink only when kans make them too long", () => {
  for (const { opponents } of Object.values(DIMENSIONS))
    for (const slot of OPPONENT_SLOTS)
      for (const melds of MELD_ROWS) {
        const range = opponents.slots[slot],
          row = placeOpponentRow(melds, range, opponents);
        assert.ok(row.left >= range.left - EPSILON);
        assert.ok(row.right <= range.right + EPSILON);
        if (rowWidth(melds) <= CALLED_ROW_WIDTH + EPSILON)
          assert.equal(row.tile, opponents.tile);
        assert.deepEqual(
          row.melds.map(({ meld, index }) => [meld, index]),
          melds.flatMap((meld) =>
            [...meld.tiles.keys()].map((index) => [meld, index]),
          ),
        );
        for (const { meld, index, sideways, added, x, y } of row.melds) {
          assert.equal(added, index === meld.addedIndex);
          assert.equal(sideways, added || index === meld.calledIndex);
          if (!added) continue;
          const called = row.melds.find(
            (tile) => tile.meld === meld && tile.index === meld.calledIndex,
          );
          assert.equal(x, called.x);
          assert.ok(y >= called.y + row.tile);
        }
      }
});

test("no two seats' tiles touch, with any melds, long rivers and set-aside norths", () => {
  for (const dimensions of Object.values(DIMENSIONS)) {
    const { opponents, river: size } = dimensions,
      tiles = placeRiver(river(20, 19), size),
      // 縦の画面の河の隅には、3 段目の伸びた牌と合わせて 4 枚分まで入る。
      norths =
        dimensions === DIMENSIONS.portrait
          ? 4 - (tiles.length - RIVER_ROWS * RIVER_ROW_TILES)
          : 4;
    for (const east of MELD_ROWS)
      for (const other of MELD_ROWS) {
        const eastRow = placeOpponentRow(east, opponents.slots.east, opponents),
          ranges = {
            ...opponents.slots,
            north: oppositeSlot(opponents.slots.north, eastRow, opponents),
          };
        const rows = OPPONENT_SLOTS.map((slot) => {
          const melds = slot === "east" ? east : other;
          return rowBoxes(
            slot,
            placeOpponentRow(melds, ranges[slot], opponents),
            melds,
            opponents.radius,
          );
        });
        assertApart(rows, "two rows touch");
      }
    // 北を抜く三人打ちでは、対面の席が空く。
    const seats = ["south", "east", "west"],
      rows = seats.slice(1).map((slot) => {
        const melds = MELD_ROWS[5],
          row = placeOpponentRow(melds, opponents.slots[slot], opponents);
        return rowBoxes(slot, row, melds, opponents.radius);
      }),
      flat = seats.flatMap((slot) => [
        tiles.map((tile) => lying(slot, tile, size.tile)),
        Array.from({ length: norths }, (_, i) =>
          lying(slot, nukiSpot(i, tiles.length, dimensions), size.tile),
        ),
      ]);
    assertApart([...rows, ...flat], "a river or a north touches other tiles");
  }
});

test("the viewer's melds stand on the hand's bottom line, end at the table's corner and shrink only when they cannot fit", () => {
  const { opponents } = DIMENSIONS.desktop;
  for (const melds of MELD_ROWS.slice(1))
    for (const rowScale of [0.4, 0.6, 1]) {
      const hand = { line: -12, rowScale, rowOffset: 0 },
        own = placeOwnMelds(melds, opponents, hand, SPAN);
      assert.equal(
        own.melds.length,
        melds.flatMap(({ tiles }) => tiles).length,
      );
      assert.ok(own.tile <= opponents.tile);
      for (const { y, sideways, added } of own.melds)
        if (!added)
          near(
            y - ((sideways ? 1 : TILE_HEIGHT) / 2) * own.tile,
            hand.line,
            "the front edge",
          );
      const right = Math.max(
        ...own.melds.map(
          ({ x, sideways }) =>
            x + ((sideways ? TILE_HEIGHT : 1) / 2) * own.tile,
        ),
      );
      assert.ok(
        right >= opponents.radius - (TILE_HEIGHT / 2 + 1) * opponents.tile,
      );
    }
});
