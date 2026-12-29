import assert from "node:assert/strict";
import test from "node:test";
import { deviceSetting } from "../src/settings/deviceSetting.ts";

const KEY = "epsilon-reviewer.names";
const names = () => deviceSetting("names", ["shown", "hidden"], "shown");
const refuse = () => {
  throw new Error("The storage is unavailable.");
};

test("a setting starts from the stored choice when it is still one of the choices", () => {
  for (const [stored, value] of [
    ["hidden", "hidden"],
    ["gone", "shown"],
    [null, "shown"],
  ]) {
    globalThis.localStorage = {
      getItem: (key) => (key === KEY ? stored : null),
    };
    assert.equal(names().read(), value);
  }
});

test("a written choice reaches the readers and the storage, and only the readers without a storage", () => {
  const stored = new Map();
  for (const storage of [
    { getItem: () => null, setItem: (key, value) => stored.set(key, value) },
    { getItem: refuse, setItem: refuse },
  ]) {
    globalThis.localStorage = storage;
    const setting = names();
    const seen = [];
    const stop = setting.subscribe(() => seen.push(setting.read()));
    setting.write("hidden");
    stop();
    setting.write("shown");
    assert.deepEqual(seen, ["hidden"]);
    assert.equal(setting.read(), "shown");
  }
  assert.deepEqual([...stored], [[KEY, "shown"]]);
});
