import test from "node:test";
import assert from "node:assert/strict";
import {
  decisionMarks,
  nearestMark,
} from "../../src/features/replay/model/decisionMarks.ts";
import { playbackReducer } from "../../src/features/replay/model/playback.ts";
import { discardAction } from "./fixtures.mjs";

// 候補は [行動 ID, 確率] の行。chosen は選んだ行。
const dahai = (tile, value, chosen = false, tsumogiri = false) => ({
  row: [discardAction(tile, { tsumogiri }), value],
  chosen,
});
const position = (...decisions) => ({ decisions });
const decision = (actor, entries) => ({
  decision: true,
  actor,
  set: {
    candidates: entries.map((entry) => entry.row),
    chosen: entries.findIndex((entry) => entry.chosen),
  },
});

const timelines = [
  [
    position(),
    // 手出しとツモ切りの 2m を合わせると最善なので、ツモ切りを選んでも一致とみなす。
    position(
      decision(0, [
        dahai("1m", 0.35),
        dahai("2m", 0.35),
        dahai("2m", 0.3, true, true),
      ]),
    ),
    position(decision(0, [dahai("1m", 0.3, true), dahai("2m", 0.7)])),
    position(decision(1, [dahai("1m", 0.02, true), dahai("2m", 0.98)])),
  ],
  [position(decision(0, [dahai("1m", 0.02, true), dahai("2m", 0.98)]))],
];

test("the viewed seat's mismatches and bad moves count a drawn and a held copy of a tile as one discard", () => {
  assert.deepEqual(decisionMarks(timelines, 0, false), {
    mismatches: [
      { roundIndex: 0, stepIndex: 2 },
      { roundIndex: 1, stepIndex: 0 },
    ],
    badMoves: [{ roundIndex: 1, stepIndex: 0 }],
  });
  assert.deepEqual(decisionMarks(timelines, 1, false), {
    mismatches: [{ roundIndex: 0, stepIndex: 3 }],
    badMoves: [{ roundIndex: 0, stepIndex: 3 }],
  });
});

test("the nearest mark before or after a position crosses rounds and skips the position itself", () => {
  const { mismatches, badMoves } = decisionMarks(timelines, 0, false);
  assert.deepEqual(nearestMark(mismatches, 0, 2, 1), {
    roundIndex: 1,
    stepIndex: 0,
  });
  assert.equal(nearestMark(mismatches, 0, 2, -1), null);
  assert.deepEqual(nearestMark(mismatches, 1, 0, -1), {
    roundIndex: 0,
    stepIndex: 2,
  });
  assert.deepEqual(nearestMark(badMoves, 0, 0, 1), {
    roundIndex: 1,
    stepIndex: 0,
  });
  assert.equal(nearestMark(badMoves, 1, 0, 1), null);
});

test("jumping to a mark moves the round and position and stops playback", () => {
  const state = {
    roundIndex: 0,
    stepIndex: 5,
    seat: 0,
    reveal: true,
    playing: true,
    animateDraw: true,
  };
  assert.deepEqual(
    playbackReducer(state, { type: "jump", roundIndex: 1, stepIndex: 0 }),
    {
      ...state,
      roundIndex: 1,
      stepIndex: 0,
      playing: false,
      animateDraw: false,
    },
  );
});
