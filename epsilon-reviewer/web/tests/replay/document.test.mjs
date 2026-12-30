import assert from "node:assert/strict";
import test from "node:test";
import { ReviewFormatError } from "../../src/replay/document/shape.ts";
import {
  ACTIONS,
  change,
  decision,
  discard,
  discardAction,
  event,
  game,
  hora,
  meld,
  resultDocument,
  round,
  table,
} from "./fixtures.mjs";
import { readGame } from "../../src/replay/document/readGame.ts";

const draw = (seat, tile, fields) =>
  change("tsumo", seat, { draw: tile }, fields);
const cut = (seat, tile, ...marks) =>
  change("dahai", seat, { draw: null, river: [0, 0, discard(tile, ...marks)] });
const choice = (seat) =>
  decision(seat, [
    [discardAction("1m"), 0.6],
    [discardAction("2m"), 0.4],
  ]);
const response = (seat) =>
  decision(seat, [
    [ACTIONS.ron, 0.9],
    [ACTIONS.pass, 0.1],
  ]);

/** 位置を「見せる物・イベント・局面の番号・判断する席」に短くする。 */
const outline = ({ positions }) =>
  positions.map(({ stage, event, frame, decisions }) =>
    [stage, event.kind, frame, ...decisions.map(({ seat }) => seat)].join(" "),
  );

for (const [name, steps, expected] of [
  [
    "a draw keeps its decision, and the discard follows",
    [draw(0, "1m"), choice(0), cut(0, "1m"), response(1), response(2)],
    ["table tsumo 1 0", "table dahai 2 1 2"],
  ],
  [
    "a riichi is declared on the draw and accepted after the responses to its discard",
    [
      draw(0, "1m"),
      choice(0),
      event("reach", 0),
      cut(0, "1m", "riichi"),
      response(1),
      change("reach_accepted", 0, { riichi: true }),
    ],
    ["table tsumo 1 0", "table dahai 2 1", "table reach_accepted 3"],
  ],
  [
    "a riichi and a dora that nobody decided before join the position they follow",
    [
      cut(0, "1m", "riichi"),
      change("reach_accepted", 0, { riichi: true }),
      draw(1, "2m"),
      event("dora", undefined, { delta: { dora: [1, 0, "2p"] } }),
      choice(1),
    ],
    ["table dahai 2", "table tsumo 4 1"],
  ],
  [
    "a dora turned after the responses to a kan keeps the table those responses saw",
    [
      change("kakan", 0, {
        melds: [0, 0, meld("KAKAN", ["P", "P", "P", "P"], { addedIndex: 3 })],
      }),
      response(1),
      event("dora", undefined, { delta: { dora: [1, 0, "2p"] } }),
    ],
    ["table kakan 1 1", "table dora 2"],
  ],
  [
    "a double ron shares one settlement, and the match result ends the match",
    [
      cut(0, "1m"),
      response(1),
      response(2),
      hora(1, 0, "1m", [24000, 26000, 25000, 25000]),
      hora(2, 0, "1m", [23000, 26000, 26000, 25000]),
      event("end_kyoku"),
      event("end_game"),
    ],
    ["table dahai 1 1 2", "round-result hora 3", "match-result end_game 3"],
  ],
  [
    "a settled last round shows the scores even without an end of the match",
    [event("ryukyoku", undefined, { outcome: { type: "ryukyoku" } })],
    ["round-result ryukyoku 0", "match-result end_game 0"],
  ],
  [
    "an unfinished record has no settlement",
    [draw(0, "1m")],
    ["table tsumo 1"],
  ],
])
  test(`positions: ${name}`, () =>
    assert.deepEqual(outline(game([round(steps)])), [
      "table start_kyoku 0",
      ...expected,
    ]));

test("a match numbers its positions through the rounds, and only the last round shows the match result", () => {
  const settled = () =>
    round([event("ryukyoku", undefined, { outcome: { type: "ryukyoku" } })]);
  const { rounds, positions } = game([settled(), settled()]);
  assert.deepEqual(
    rounds.map(({ first, end }) => [first, end]),
    [
      [0, 2],
      [2, 5],
    ],
  );
  assert.deepEqual(
    positions.map((position) => position.round),
    [0, 0, 1, 1, 1],
  );
});

test("tables apply the splices, and what did not change stays the same object", () => {
  const start = table({ 0: { hand: ["1m", "2m", "3m"] } });
  const { tables } = game([
    round(
      [
        draw(0, "4m", { remaining: 59 }),
        change("dahai", 0, {
          draw: null,
          hand: [1, 2, "3m", "4m"],
          river: [0, 0, discard("2m")],
        }),
      ],
      { start },
    ),
  ]).rounds[0];
  assert.equal(tables[1].remaining, 59);
  assert.equal(tables[1].players[0].hand, tables[0].players[0].hand);
  assert.deepEqual(tables[2].players[0].hand, ["1m", "3m", "4m"]);
  assert.equal(tables[2].players[1], tables[0].players[1]);
  assert.equal(tables[2].dora, start.dora);
});

test("a decision is named by the event that followed it", () => {
  const { positions } = game([
    round([draw(0, "1m"), choice(0), cut(0, "1m"), response(1)], {
      firstEvent: 7,
    }),
  ]);
  assert.deepEqual(
    positions.flatMap(({ decisions }) => decisions.map((it) => it.eventIndex)),
    [9, 10],
  );
});

const north = (nuki) => change("kita", 1, { nuki });
for (const [name, position, edit] of [
  ["an older format", "format", (d) => (d.format = 6)],
  ["no model", "model", (d) => delete d.model],
  ["no final scores", "record.finalScores", (d) => delete d.record.finalScores],
  [
    "a round that starts elsewhere",
    "rounds[0].steps",
    (d) => d.rounds[0].steps.shift(),
  ],
  [
    "a tile that does not exist",
    "rounds[0].start.players[0].hand[0]",
    (d) => (d.rounds[0].start.players[0].hand = ["0m"]),
  ],
  [
    "a splice past the end",
    "rounds[0].steps[1].delta",
    (d) => (d.rounds[0].steps[1].delta.players[0].hand = [1, 0, "1m"]),
  ],
  [
    "a decision without candidates",
    "rounds[0].steps[2]",
    (d) => (d.rounds[0].steps[2].candidates = []),
  ],
  [
    "a choice outside the candidates",
    "rounds[0].steps[2]",
    (d) => (d.rounds[0].steps[2].chosen = 2),
  ],
  [
    "an unknown action",
    "rounds[0].steps[2].candidates[0]",
    (d) => (d.rounds[0].steps[2].candidates[0] = [373, 0.5]),
  ],
  [
    "a probability above one",
    "rounds[0].steps[2].candidates[0]",
    (d) => (d.rounds[0].steps[2].candidates[0][1] = 1.1),
  ],
  [
    "a call without its tiles",
    "rounds[0].steps[2].candidates[0]",
    (d) => (d.rounds[0].steps[2].candidates[0] = [ACTIONS.chi(), 0.5]),
  ],
  [
    "a discard with the tiles of a call",
    "rounds[0].steps[2].candidates[0]",
    (d) => d.rounds[0].steps[2].candidates[0].push(["1m"]),
  ],
  [
    "a draw without a tile",
    "rounds[0].steps[1]",
    (d) => delete d.rounds[0].steps[1].delta,
  ],
  [
    "a discard that nobody made",
    "rounds[0].steps[3]",
    (d) => delete d.rounds[0].steps[3].actor,
  ],
  [
    "an outcome on a discard",
    "rounds[0].steps[3]",
    (d) => (d.rounds[0].steps[3].outcome = { type: "ryukyoku" }),
  ],
  [
    "a closed kan that was called",
    "rounds[0].steps[3].delta.players[0].melds",
    (d) =>
      (d.rounds[0].steps[3].delta.players[0].melds = [
        0,
        0,
        meld("ANKAN", ["1m", "1m", "1m", "1m"]),
      ]),
  ],
])
  test(`a document is refused with the place of ${name}`, () => {
    const document = resultDocument([
      round([draw(0, "1m"), choice(0), cut(0, "1m")]),
    ]);
    edit(document);
    assert.throws(
      () => readGame(document),
      (error) =>
        error instanceof ReviewFormatError &&
        error.message.startsWith(`${position} `),
    );
  });

test("a loss may exceed one but not be negative, and three players have three seats and four norths", () => {
  const valued = (loss) =>
    resultDocument(
      [round([draw(0, "1m"), decision(0, [[discardAction("1m"), loss]])])],
      { temperature: 0.01 },
    );
  assert.equal(readGame(valued(1.5)).temperature, 0.01);
  assert.throws(() => readGame(valued(-0.1)), ReviewFormatError);

  const three = (step) => () =>
    game([round([step], { start: table({}, {}, 3) })], {}, 3);
  assert.equal(three(north(4))().rounds[0].seats, 3);
  assert.throws(three(north(5)), ReviewFormatError);
  assert.throws(three(draw(3, "1p")), ReviewFormatError);
});
