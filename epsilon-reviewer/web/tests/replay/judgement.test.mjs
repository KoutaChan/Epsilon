import assert from "node:assert/strict";
import test from "node:test";
import {
  readCandidates,
  topCandidates,
} from "../../src/replay/document/candidates.ts";
import {
  gradeLoss,
  judgeDecisions,
  summarize,
} from "../../src/replay/document/judgement.ts";
import { lossFormat } from "../../src/replay/document/loss.ts";
import {
  ACTIONS,
  change,
  decision,
  discard,
  discardAction,
  game,
  round,
} from "./fixtures.mjs";

const held = (tile, fields) => discardAction(tile, fields);
const drawn = (tile, fields) =>
  discardAction(tile, { tsumogiri: true, ...fields });

test("candidates name their action, and losses turn into probabilities by the temperature", () => {
  const rows = [
    [drawn("5pr", { riichi: true }), 0],
    [ACTIONS.pon(), 0.01, ["5s", "5sr"]],
    [ACTIONS.nuki, 0.02],
  ];
  const [riichi, pon, nuki] = readCandidates(
    { candidates: rows, chosen: 1 },
    0.01,
  );
  assert.deepEqual(
    [riichi, pon, nuki].map(({ type, tsumogiri, tiles, loss, chosen }) => [
      type,
      tsumogiri,
      tiles,
      loss,
      chosen,
    ]),
    [
      ["RIICHI_DAHAI", true, ["5pr"], 0, false],
      ["PON", false, ["5s", "5sr"], 0.01, true],
      ["NUKI", false, [], 0.02, false],
    ],
  );
  assert.ok(
    Math.abs(pon.probability / riichi.probability - Math.exp(-1)) < 1e-6,
  );
  const [plain] = readCandidates(
    { candidates: [[held("1m"), 0.25]] },
    undefined,
  );
  assert.deepEqual(
    [plain.probability, plain.loss, plain.chosen],
    [0.25, null, false],
  );
});

test("the list keeps the top three and the actual choice below them, unless a scenario is compared", () => {
  const read = (chosen) =>
    readCandidates(
      {
        candidates: ["1m", "2m", "3m", "4m", "5m"].map((tile, index) => [
          held(tile),
          0.5 - index / 10,
        ]),
        chosen,
      },
      undefined,
    );
  const tilesOf = ({ top, outside, yielding }) => [
    top.map(({ tiles }) => tiles[0]),
    outside?.tiles[0],
    yielding?.tiles[0],
  ];
  const top = ["1m", "2m", "3m"];
  assert.deepEqual(tilesOf(topCandidates(read(4), false)), [top, "5m", "3m"]);
  assert.deepEqual(tilesOf(topCandidates(read(2), false)), [
    top,
    undefined,
    undefined,
  ]);
  assert.deepEqual(tilesOf(topCandidates(read(4), true)), [
    top,
    undefined,
    "3m",
  ]);
});

/** 1 つの判断だけの対局での、その判断の評価。 */
function judge(candidates, chosen, temperature) {
  const [judgement] = judgeDecisions(
    game([round([decision(0, candidates, chosen)])], { temperature }),
  );
  return judgement && [judgement.matched, judgement.badMove, judgement.loss];
}

for (const [name, temperature, candidates, chosen, expected] of [
  [
    "a held and a drawn copy add up",
    undefined,
    [
      [held("1m"), 0.4],
      [held("2m"), 0.35],
      [drawn("2m"), 0.25],
    ],
    2,
    [true, false, null],
  ],
  [
    "a red five is another tile",
    undefined,
    [
      [held("5m"), 0.6],
      [held("5mr"), 0.4],
    ],
    1,
    [false, false, null],
  ],
  [
    "a riichi is another move than the same discard",
    undefined,
    [
      [held("1m", { riichi: true }), 0.96],
      [held("1m"), 0.04],
    ],
    1,
    [false, true, null],
  ],
  [
    "ways to call stay apart",
    undefined,
    [
      [ACTIONS.chi(1), 0.5, ["4p", "5p"]],
      [ACTIONS.chi(2), 0.3, ["5p", "6p"]],
      [ACTIONS.pass, 0.2],
    ],
    1,
    [false, false, null],
  ],
  [
    "exactly five percent is no bad move",
    undefined,
    [
      [held("1m"), 0.95],
      [held("2m"), 0.02],
      [drawn("2m"), 0.03],
    ],
    1,
    [false, false, null],
  ],
  [
    "a tie survives the rounding of a sum",
    undefined,
    [
      [held("1m"), 0.3],
      [held("2m"), 0.1],
      [drawn("2m"), 0.2],
    ],
    0,
    [true, false, null],
  ],
  [
    "the best of many small choices is no bad move",
    undefined,
    [..."123456789"].flatMap((n) =>
      ["m", "p", "s"].map((suit) => [held(n + suit), 1 / 27]),
    ),
    3,
    [true, false, null],
  ],
  [
    "the better of two copies counts",
    0.01,
    [
      [held("1m"), 0],
      [held("2m"), 0.02],
      [drawn("2m"), 0.001],
    ],
    1,
    [false, false, 0.001],
  ],
  [
    "a loss of the threshold is a bad move",
    0.01,
    [
      [held("1m"), 0],
      [held("2m"), 0.005],
    ],
    1,
    [false, true, 0.005],
  ],
  [
    "every best move matches",
    0.01,
    [
      [held("1m"), 0],
      [held("2m"), 0],
    ],
    1,
    [true, false, 0],
  ],
  [
    "one tile in two copies is no choice",
    undefined,
    [
      [held("1m"), 0.5],
      [drawn("1m"), 0.5],
    ],
    0,
    undefined,
  ],
  [
    "an unrecorded choice is not judged",
    undefined,
    [
      [held("1m"), 0.5],
      [held("2m"), 0.5],
    ],
    undefined,
    undefined,
  ],
])
  test(`judging: ${name}`, () =>
    assert.deepEqual(judge(candidates, chosen, temperature), expected));

test("a summary counts the judged decisions and averages their losses", () => {
  const choose = (seat, chosen) =>
    decision(
      seat,
      [
        [held("1m"), 0],
        [held("2m"), 0.003],
        [held("3m"), 0.009],
      ],
      chosen,
    );
  const cut = change("dahai", 0, { river: [0, 0, discard("1m")] });
  const judgements = judgeDecisions(
    game([round([choose(0, 0), cut, choose(0, 2), choose(1, 1)])], {
      temperature: 0.01,
    }),
  );
  assert.deepEqual(
    judgements.map(({ position, seat }) => [position, seat]),
    [
      [0, 0],
      [1, 0],
      [1, 1],
    ],
  );
  assert.deepEqual(summarize(judgements), {
    reviewed: 3,
    matched: 1,
    badMoves: 1,
    meanLoss: 0.004,
  });
  assert.equal(summarize([]).meanLoss, null);
});

test("a loss is graded by half-open bands and written in the unit of the reward the model learned", () => {
  assert.deepEqual([0, 0.0019, 0.002, 0.0049, 0.005].map(gradeLoss), [
    "best",
    "near",
    "inaccuracy",
    "inaccuracy",
    "mistake",
  ]);
  const format = (reward) => lossFormat(reward, "en", (key) => key)(0.0125);
  assert.equal(
    format({ unit: "TENHOU_PT", scale: 90, ranks: [] }),
    "1.13 replay.unitTenhouPt",
  );
  assert.equal(
    format({ unit: "RANK", scale: 1.5, ranks: [] }),
    "0.019 replay.unitRank",
  );
  assert.equal(
    format({ unit: "POINTS", scale: 48, ranks: [] }),
    "0.60 replay.unitPoints",
  );
  assert.equal(format(undefined), "0.013");
});
