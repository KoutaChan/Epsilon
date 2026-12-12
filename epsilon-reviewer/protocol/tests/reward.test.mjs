import assert from "node:assert/strict";
import test from "node:test";
import { REWARD_UNITS, isRankReward } from "../model.ts";
import {
  REWARD_UNIT_KEYS,
  lossInRewardUnit,
  rewardUnitKey,
} from "../result.ts";

const TENHOU = { unit: "TENHOU_PT", scale: 135, ranks: [90, 45, 0, -135] };
const RANK = { unit: "RANK", scale: 1.5, ranks: [1.5, 0.5, -0.5, -1.5] };

test("a loss times the scale of the reward is the loss in the unit of the reward", () => {
  assert.equal(lossInRewardUnit(0.002, TENHOU), 0.002 * 135);
  assert.equal(lossInRewardUnit(1, TENHOU), 135);
  assert.equal(lossInRewardUnit(0.2, RANK), 0.2 * 1.5);
  assert.equal(lossInRewardUnit(0, TENHOU), 0);
});

test("the ranks of a reward are the utilities of the ranks times the scale", () => {
  const utilities = [2 / 3, 1 / 3, 0, -1];
  utilities.forEach((utility, rank) =>
    assert.ok(
      Math.abs(lossInRewardUnit(utility, TENHOU) - TENHOU.ranks[rank]) < 1e-9,
    ),
  );
});

test("a model without a reward keeps its losses and names no unit", () => {
  assert.equal(lossInRewardUnit(0.002, undefined), 0.002);
  assert.equal(rewardUnitKey(undefined), null);
});

test("every reward unit has its own language key", () => {
  assert.deepEqual(Object.keys(REWARD_UNIT_KEYS), [...REWARD_UNITS]);
  assert.equal(rewardUnitKey(TENHOU), "replay.unitTenhouPt");
  assert.equal(rewardUnitKey(RANK), "replay.unitRank");
  assert.equal(
    new Set(Object.values(REWARD_UNIT_KEYS)).size,
    REWARD_UNITS.length,
  );
});

test("only a unit, a positive scale and a list of numbers make a reward", () => {
  assert.ok(isRankReward(TENHOU));
  assert.ok(isRankReward(RANK));
  for (const value of [
    undefined,
    null,
    [],
    "TENHOU_PT",
    { ...TENHOU, unit: "TENHOU" },
    { ...TENHOU, scale: 0 },
    { ...TENHOU, scale: "135" },
    { ...TENHOU, scale: Infinity },
    { ...TENHOU, ranks: [] },
    { ...TENHOU, ranks: [90, "45", 0, -135] },
    { ...TENHOU, ranks: [90, NaN, 0, -135] },
    { unit: "TENHOU_PT", scale: 135 },
  ])
    assert.equal(isRankReward(value), false, JSON.stringify(value));
});
