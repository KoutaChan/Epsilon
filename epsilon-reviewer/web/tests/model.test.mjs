import assert from "node:assert/strict";
import test from "node:test";
import {
  canEvaluateScenario,
  modelFor,
  modelKey,
} from "../src/model/catalog.ts";

const model = (modelId, revision, available = true, seats = 4) => ({
  modelId,
  revision,
  seats,
  available,
});
const NANO = model("nano", "ppo17");
const PRISM = model("prism", "v760");
const SANMA_OLD = model("prism-3p", "v300", true, 3);
const SANMA = model("prism-3p", "v355", true, 3);
const down = (entry) => ({ ...entry, available: false });
const chosen = (models, seats, ...choices) =>
  modelFor(
    { models, defaultModels: [PRISM, SANMA] },
    seats,
    choices.map(modelKey),
  );

test("a record is analysed by the newest usable choice, else the default, else the first model of its player count", () => {
  const all = [NANO, PRISM, SANMA_OLD, SANMA];
  assert.equal(chosen(all, 4), PRISM);
  assert.equal(chosen(all, 3), SANMA);
  assert.equal(chosen(all, 4, SANMA_OLD, NANO), NANO);
  assert.equal(chosen(all, 3, SANMA_OLD, NANO), SANMA_OLD);
  assert.equal(chosen([NANO, down(PRISM)], 4, PRISM), NANO);
  assert.equal(chosen([NANO, down(SANMA)], 3, SANMA), undefined);
});

test("a what-if needs the model that wrote the result, or the last revision of that model", () => {
  const evaluable = (...models) =>
    canEvaluateScenario({ models, defaultModels: [] }, PRISM);
  const next = model("prism", "v800");
  assert.equal(evaluable(PRISM, down(next)), true);
  assert.equal(evaluable(down(PRISM), next), true);
  assert.equal(evaluable(next), true);
  assert.equal(evaluable(NANO, next, down(PRISM)), false);
  assert.equal(evaluable(NANO), false);
});
