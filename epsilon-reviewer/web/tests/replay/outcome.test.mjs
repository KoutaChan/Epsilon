import assert from "node:assert/strict";
import test from "node:test";
import { shownTiles } from "../../src/replay/document/events.ts";
import {
  limitName,
  ranking,
  summarizeRound,
} from "../../src/replay/document/outcome.ts";
import {
  ACTIONS,
  change,
  decision,
  discard,
  event,
  game,
  hora,
  meld,
  round,
  table,
} from "./fixtures.mjs";

/** 局の結果の位置での精算のまとめ。 */
function settle(steps, start = table()) {
  const { rounds, positions } = game([round(steps, { start })]);
  const { frame, outcomes } = positions.find(
    ({ stage }) => stage === "round-result",
  );
  const { tables } = rounds[0];
  return summarizeRound(tables[0], tables[frame], outcomes);
}
const marks = ({ seats }) => seats.map(({ mark }) => mark);

test("a win marks its winners and the seat that dealt in, and changes include the riichi sticks", () => {
  const tsumo = settle([
    change("reach_accepted", 1, { riichi: true, score: 24000 }),
    hora(1, 1, "9s", [23000, 32000, 23000, 22000]),
  ]);
  assert.deepEqual(
    tsumo.wins.map(({ actor }) => actor),
    [1],
  );
  assert.equal(tsumo.draw, null);
  assert.deepEqual(marks(tsumo), [null, "tsumo", null, null]);
  assert.deepEqual(
    tsumo.seats.map(({ change }) => change),
    [-2000, 7000, -2000, -3000],
  );
  assert.deepEqual(
    tsumo.seats.map(({ rank }) => rank),
    [2, 1, 3, 4],
  );

  const doubleRon = settle([
    hora(1, 0, "1m", [24000, 26000, 25000, 25000]),
    hora(2, 0, "1m", [23000, 26000, 26000, 25000]),
  ]);
  assert.deepEqual(marks(doubleRon), ["dealIn", "ron", "ron", null]);
  assert.deepEqual(
    doubleRon.seats.map(({ change }) => change),
    [-2000, 1000, 1000, 0],
  );
});

test("a win whose score the record does not explain is still settled", () => {
  const win = hora(1, 0, "1m", [24000, 26000, 25000, 25000]);
  delete win.outcome.details;
  const summary = settle([win]);
  assert.equal(summary.wins[0].details, undefined);
  assert.deepEqual(marks(summary), ["dealIn", "ron", null, null]);
});

for (const [name, remaining, players, expected] of [
  [
    "tenpai seats are read from the payments",
    0,
    [{ score: 26500 }, { score: 23500 }, { score: 26500 }, { score: 23500 }],
    ["exhaustive", ["tenpai", "noten", "tenpai", "noten"]],
  ],
  [
    "a riichi stick is not a payment",
    0,
    [
      { score: 27000, riichi: true },
      { score: 24000 },
      { score: 24000 },
      { score: 24000 },
    ],
    ["exhaustive", ["tenpai", "noten", "noten", "noten"]],
  ],
  [
    "without payments nobody knows who was tenpai",
    0,
    [{ score: 24000, riichi: true }, {}, {}, {}],
    ["exhaustive", [null, null, null, null]],
  ],
  [
    "tiles left in the wall mean an abortive draw",
    12,
    [{ score: 24000, riichi: true }, {}, {}, {}],
    ["abortive", [null, null, null, null]],
  ],
  [
    "a larger payment is a nagashi mangan",
    0,
    [{ score: 37000 }, { score: 21000 }, { score: 21000 }, { score: 21000 }],
    ["nagashi", ["nagashi", null, null, null]],
  ],
])
  test(`draws: ${name}`, () => {
    const summary = settle([
      event("ryukyoku", undefined, {
        outcome: { type: "ryukyoku" },
        delta: {
          remaining,
          players: players.map((fields, seat) => ({ seat, ...fields })),
        },
      }),
    ]);
    assert.deepEqual([summary.draw, marks(summary)], expected);
  });

test("seats rank by score, and a tie goes to the seat nearer the first dealer", () =>
  assert.deepEqual(ranking([25000, 30000, 25000, 20000]), [1, 0, 2, 3]));

test("a win is named by its han and fu, except a yakuman counted by its multiple", () => {
  const name = (han, fu, yakuman = 0) =>
    limitName({ han, fu, yakuman, points: 0, yaku: [] });
  assert.deepEqual(
    [
      [3, 60],
      [3, 70],
      [4, 30],
      [4, 40],
      [5, 30],
      [6, 30],
      [7, 30],
      [8, 30],
      [10, 30],
      [11, 30],
      [12, 30],
      [13, 30],
      [0, undefined, 1],
    ].map((value) => name(...value)),
    [
      null,
      "mangan",
      null,
      "mangan",
      "mangan",
      "haneman",
      "haneman",
      "baiman",
      "baiman",
      "sanbaiman",
      "sanbaiman",
      "kazoeYakuman",
      null,
    ],
  );
});

const pon = meld("PON", ["P", "P", "P"]);
const ankan = meld("ANKAN", ["1p", "1p", "1p", "1p"], {
  from: -1,
  calledIndex: -1,
});
const kakan = meld("KAKAN", ["P", "P", "P", "P"], { addedIndex: 3 });
// 判断の後のドラは、前の位置に入らずに、自分の位置を持つ。
const decided = decision(0, [[ACTIONS.pass, 1]]);
for (const [name, step, expected, start = {}] of [
  [
    "a visible draw",
    change("tsumo", 0, { draw: "1m" }),
    ["replay.draw", ["1m"]],
  ],
  [
    "a hidden draw",
    change("tsumo", 1, { draw: "1m" }),
    ["replay.draw", ["back"]],
  ],
  [
    "a drawn discard",
    change("dahai", 1, { river: [0, 0, discard("5mr", "tsumogiri")] }),
    ["action.tsumogiri.DAHAI", ["5mr"]],
  ],
  [
    "a riichi discard",
    change("dahai", 1, { river: [0, 0, discard("1m", "riichi")] }),
    ["action.RIICHI_DAHAI", ["1m"]],
  ],
  [
    "a call",
    change("pon", 1, { melds: [1, 0, pon] }),
    ["action.PON", ["P", "P", "P"]],
    { melds: [ankan] },
  ],
  [
    "an added kan after an older kan",
    change("kakan", 1, { melds: [1, 1, kakan] }),
    ["action.KAKAN", ["P", "P", "P", "P"]],
    { melds: [ankan, pon] },
  ],
  ["a kita", change("kita", 1, { nuki: 1 }), ["action.NUKI", ["N"]]],
  [
    "a new dora",
    event("dora", undefined, { delta: { dora: [1, 0, "2p"] } }),
    ["event.dora", ["2p"]],
  ],
  ["a win", hora(1, 0, "5sr"), ["action.RON_AGARI", ["5sr"]]],
  ["a win by draw", hora(1, 1, "5sr"), ["action.TSUMO_AGARI", ["5sr"]]],
])
  test(`events: ${name}`, () => {
    const { event } = game([
      round([decided, step], { start: table({ 1: start }) }),
    ]).positions[1];
    assert.deepEqual(
      [event.action, shownTiles(event, (seat) => seat === 0)],
      expected,
    );
    assert.equal(event.seat, step.actor ?? -1);
  });
