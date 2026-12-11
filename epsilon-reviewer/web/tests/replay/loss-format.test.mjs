import assert from "node:assert/strict";
import test from "node:test";
import { MISTAKE_LOSS } from "../../src/features/replay/model/decisionGrade.ts";
import {
  lossFormatter,
  lossUnitOf,
} from "../../src/features/replay/model/lossFormat.ts";

const FOUR = { unit: "TENHOU_PT", scale: 135, ranks: [90, 45, 0, -135] };
const THREE = { unit: "TENHOU_PT", scale: 135, ranks: [135, 0, -135] };
const RANK = { unit: "RANK", scale: 1.5, ranks: [1.5, 0.5, -0.5, -1.5] };
const UNITS = { "replay.unitTenhouPt": "pt", "replay.unitRank": "rank" };
const unitName = (key) => UNITS[key];

test("a loss of a model that learned Tenhou points reads in points with two decimals, in four and three players", () => {
  for (const reward of [FOUR, THREE]) {
    const format = lossFormatter(reward, "ja", unitName, "reward");
    assert.equal(format(0.005), "0.68 pt");
    assert.equal(format(0.0003), "0.04 pt");
    assert.equal(format(0), "0.00 pt");
    assert.equal(format(0.02), "2.70 pt");
    // 悪手のしきい値も同じ単位で読む。
    assert.equal(format(MISTAKE_LOSS), "0.68 pt");
  }
});

test("a loss of a model that learned ranks reads in ranks with three decimals", () => {
  const format = lossFormatter(RANK, "en", unitName, "reward");
  assert.equal(format(0.005), "0.008 rank");
  assert.equal(format(0.2), "0.300 rank");
});

test("a loss of a model without a reward keeps its utility with three decimals and no unit", () => {
  for (const lossUnit of ["reward", "raw"]) {
    const format = lossFormatter(undefined, "ja", unitName, lossUnit);
    assert.equal(format(0.005), "0.005");
    assert.equal(format(0.0003), "0.000");
    assert.equal(format(1.5), "1.500");
  }
});

test("the raw loss setting shows the utility with three decimals and no unit even for a model with a reward, in four and three players", () => {
  for (const reward of [FOUR, THREE, RANK]) {
    const format = lossFormatter(reward, "ja", unitName, "raw");
    assert.equal(format(0.005), "0.005");
    assert.equal(format(0.0003), "0.000");
    // 悪手のしきい値も従来の値で読む。
    assert.equal(format(MISTAKE_LOSS), "0.005");
  }
});

test("the loss setting read back from the device is the reward unit unless the raw value was kept", () => {
  assert.equal(lossUnitOf(null), "reward");
  assert.equal(lossUnitOf("reward"), "reward");
  assert.equal(lossUnitOf("raw"), "raw");
  assert.equal(lossUnitOf("pt"), "reward");
});
