import assert from "node:assert/strict";
import test from "node:test";
import { deviceSetting } from "../src/settings/deviceSetting.ts";

globalThis.window = new EventTarget();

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

/** Map に残す localStorage。 */
const storageOf = (stored) => ({
  getItem: (key) => stored.get(key) ?? null,
  setItem: (key, value) => stored.set(key, value),
});

test("a written choice reaches the readers and the storage, and only the readers without a storage", () => {
  const stored = new Map();
  for (const storage of [
    storageOf(stored),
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

test("a choice written in another tab reaches the readers", () => {
  const stored = new Map([[KEY, "shown"]]);
  globalThis.localStorage = storageOf(stored);
  const setting = names();
  const seen = [];
  const stop = setting.subscribe(() => seen.push(setting.read()));
  for (const value of ["hidden", "shown"]) {
    stored.set(KEY, value);
    window.dispatchEvent(new Event("storage"));
    stop();
  }
  assert.deepEqual(seen, ["hidden"]);
  assert.equal(setting.read(), "shown");
});
