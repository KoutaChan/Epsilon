import assert from "node:assert/strict";
import test from "node:test";
import {
  arrangeHand,
  changedSpots,
  restore,
  scenarioEdits,
  spotKey,
  withNumber,
  withRiverTile,
  withTile,
} from "../../src/replay/scenario/edit.ts";
import {
  canEdit,
  canRestore,
  nukiRange,
  numberRange,
  tileChoices,
} from "../../src/replay/scenario/limits.ts";
import { discard, meld, table } from "./fixtures.mjs";

const HAND = [
  "5m",
  "5m",
  "5m",
  "3p",
  "4p",
  "5pr",
  "7s",
  "7s",
  "8s",
  "9s",
  "W",
  "W",
  "P",
];
const TABLE = table(
  {
    0: { hand: HAND, draw: "1s", river: [discard("9p", "tsumogiri")] },
    1: { river: [discard("P", "called"), discard("2m", "riichi")] },
    2: { melds: [meld("PON", ["P", "P", "P"], { from: 1 })] },
  },
  { kyotaku: 2, honba: 1 },
);
const DRAWN = { kind: "hand", seat: 0, index: 13 };
const FIRST = { kind: "hand", seat: 0, index: 0 };
const DORA = { kind: "dora", index: 0 };
const river = (seat, index) => ({ kind: "river", seat, index });

/** 席 0 の判断。start は局の始めの供託。 */
const base = (
  now,
  {
    trigger = { kind: "tsumo", seat: 0 },
    drawn = [0, 1, 2, 3],
    start = 1,
  } = {},
) => ({
  round: { tables: [table({}, { kyotaku: start })] },
  seat: 0,
  table: now,
  trigger,
  drawn: new Set(drawn),
});

test("an edit is sent only for what changed, and restoring every spot leaves nothing", () => {
  const changes = [
    [
      river(1, 1),
      (now) =>
        withRiverTile(now, river(1, 1), {
          ...discard("3m", "riichi"),
          tsumogiri: true,
        }),
    ],
    [FIRST, (now) => withTile(now, FIRST, "1m")],
    [DRAWN, (now) => withTile(now, DRAWN, "2s")],
    [DORA, (now) => withTile(now, DORA, "E")],
    [
      { kind: "score", seat: 3 },
      (now) => withNumber(now, { kind: "score", seat: 3 }, 26000),
    ],
    [{ kind: "honba" }, (now) => withNumber(now, { kind: "honba" }, 2)],
    [{ kind: "kyotaku" }, (now) => withNumber(now, { kind: "kyotaku" }, 3)],
  ];
  const edited = changes.reduce((now, [, edit]) => edit(now), TABLE);
  assert.deepEqual(changedSpots(TABLE, edited).map(spotKey), [
    "hand:0:0",
    "hand:0:13",
    "river:1:1",
    "score:3",
    "dora:0",
    "honba",
    "kyotaku",
  ]);
  assert.deepEqual(scenarioEdits(TABLE, edited), {
    rivers: [{ seat: 1, index: 1, tile: "3m", tsumogiri: true }],
    dora: [{ index: 0, tile: "E" }],
    hand: [
      { index: 0, tile: "1m" },
      { index: 13, tile: "2s" },
    ],
    scores: [25000, 25000, 25000, 26000],
    honba: 2,
    kyotaku: 3,
  });
  assert.equal(edited.players[2], TABLE.players[2]);
  const restored = changes.reduce(
    (now, [spot]) => restore(now, TABLE, spot),
    edited,
  );
  assert.deepEqual(changedSpots(TABLE, restored), []);
  assert.deepEqual(scenarioEdits(TABLE, restored), {});
});

test("the shown hand is sorted again, and each place remembers where its tile was", () => {
  assert.equal(arrangeHand(TABLE, 0).table, TABLE);
  const arranged = arrangeHand(withTile(TABLE, FIRST, "E"), 0);
  assert.deepEqual(arranged.table.players[0].hand, [
    "5m",
    "5m",
    "3p",
    "4p",
    "5pr",
    "7s",
    "7s",
    "8s",
    "9s",
    "E",
    "W",
    "W",
    "P",
  ]);
  assert.deepEqual(
    arranged.origins,
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 10, 11, 12],
  );
  assert.equal(arranged.table.players[0].draw, "1s");
});

test("called river tiles and the hand of a seat in riichi stay as they were", () => {
  assert.equal(canEdit(TABLE, river(1, 0)), false);
  assert.equal(canEdit(TABLE, river(1, 1)), true);
  assert.equal(canEdit(TABLE, river(1, 2)), false);
  assert.equal(canEdit(TABLE, DRAWN), true);
  assert.equal(canEdit(table({ 0: { hand: HAND } }), DRAWN), false);
  assert.equal(
    canEdit(table({ 0: { hand: HAND, draw: "1s", riichi: true } }), DRAWN),
    false,
  );
});

const choice = (now, spot, tile) =>
  tileChoices(base(now), now, spot)
    .flat()
    .find((it) => it.tile === tile);

test("a tile can be placed while a copy of it is unseen, counting a called tile once", () => {
  assert.deepEqual(choice(TABLE, DORA, "5m"), {
    tile: "5m",
    visible: 3,
    current: false,
    full: true,
  });
  assert.deepEqual(choice(TABLE, DORA, "5mr"), {
    tile: "5mr",
    visible: 0,
    current: false,
    full: false,
  });
  assert.deepEqual(choice(TABLE, DORA, "P"), {
    tile: "P",
    visible: 4,
    current: false,
    full: true,
  });
  // 今の牌は、変える所を除いて数え、いつも選び直せる。
  assert.deepEqual(choice(TABLE, FIRST, "5m"), {
    tile: "5m",
    visible: 2,
    current: true,
    full: false,
  });
  const three = table({ 0: { hand: HAND } }, {}, 3);
  const tiles = tileChoices(base(three), three, DORA)
    .flat()
    .map(({ tile }) => tile);
  assert.deepEqual(
    tiles.filter((tile) => tile[1] === "m"),
    ["1m", "9m"],
  );
});

test("a spot is restored only while its old value can still be chosen", () => {
  const swapped = withTile(TABLE, FIRST, "1p");
  assert.equal(canRestore(base(TABLE), swapped, FIRST), true);
  assert.equal(
    canRestore(base(TABLE), withTile(swapped, DORA, "5m"), FIRST),
    false,
  );
});

test("the riichi sticks never fall below those paid in this round", () => {
  assert.deepEqual(
    numberRange(base(TABLE, { start: 0 }), TABLE, { kind: "kyotaku" }),
    { min: 2, max: 20 },
  );
  assert.deepEqual(numberRange(base(TABLE), TABLE, { kind: "honba" }), {
    min: 0,
    max: 20,
  });
});

for (const [name, players, remaining, setting, expected] of [
  [
    "a seat adds the unseen norths while the wall lasts",
    { 1: { nuki: 1 } },
    30,
    {},
    { min: 0, max: 4, free: 3, reason: null },
  ],
  [
    "the norths in the hand are seen",
    { 0: { hand: ["N", "N"] }, 1: { nuki: 1 } },
    30,
    {},
    { min: 0, max: 2, free: 1, reason: null },
  ],
  [
    "a seat that has not drawn",
    {},
    30,
    { drawn: [0, 2] },
    { min: 0, max: 0, free: 4, reason: "noDraw" },
  ],
  [
    "every north is seen",
    { 1: { nuki: 1 }, 2: { nuki: 3 } },
    30,
    {},
    { min: 0, max: 1, free: 0, reason: "full" },
  ],
  ["the wall is empty", {}, 0, {}, { min: 0, max: 0, free: 4, reason: "wall" }],
  [
    "the last tile waits for the replacement draw",
    {},
    1,
    { trigger: { kind: "kakan", seat: 2 } },
    { min: 0, max: 0, free: 4, reason: "reserved" },
  ],
  [
    "the north being answered stays",
    { 1: { nuki: 1 } },
    30,
    { trigger: { kind: "kita", seat: 1 } },
    { min: 1, max: 4, free: 3, reason: "response" },
  ],
])
  test(`norths: ${name}`, () => {
    const now = table(players, { remaining }, 3);
    assert.deepEqual(nukiRange(base(now, setting), now, 1), expected);
  });

test("taking norths out draws replacements from the wall", () => {
  const now = table({}, { remaining: 30 }, 3);
  const spot = { kind: "nuki", seat: 1 };
  const edited = withNumber(now, spot, 2);
  assert.equal(edited.remaining, 28);
  assert.deepEqual(scenarioEdits(now, edited), { nuki: [0, 2, 0] });
  assert.equal(restore(edited, now, spot).remaining, 30);
});
