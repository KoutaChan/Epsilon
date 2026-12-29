import assert from "node:assert/strict";
import test from "node:test";
import { deviceSetting } from "../../src/settings/deviceSetting.ts";

const NAMES = ["shown", "hidden"];

/** localStorage を差し替える。storage が null なら、読み書きで例外を投げる。 */
function useStorage(storage) {
  const fail = () => {
    throw new Error("storage is unavailable");
  };
  globalThis.localStorage = storage
    ? {
        getItem: (key) => storage.get(key) ?? null,
        setItem: (key, value) => storage.set(key, value),
      }
    : { getItem: fail, setItem: fail };
}

test("a setting starts from the stored choice and falls back when it is not one of the choices", () => {
  const storage = new Map([["epsilon-reviewer.names", "hidden"]]);
  useStorage(storage);
  assert.equal(deviceSetting("names", NAMES, "shown").read(), "hidden");
  storage.set("epsilon-reviewer.names", "gone");
  assert.equal(deviceSetting("names", NAMES, "shown").read(), "shown");
  storage.clear();
  assert.equal(deviceSetting("names", NAMES, "shown").read(), "shown");
});

for (const storage of [new Map(), null])
  test(`a written choice reaches every reader ${storage ? "and the storage" : "without storage"}`, () => {
    useStorage(storage);
    const setting = deviceSetting("names", NAMES, "shown");
    const seen = [];
    const stop = setting.subscribe(() => seen.push(setting.read()));
    setting.write("hidden");
    stop();
    setting.write("shown");
    assert.deepEqual(seen, ["hidden"]);
    assert.equal(setting.read(), "shown");
    if (storage)
      assert.deepEqual([...storage], [["epsilon-reviewer.names", "shown"]]);
  });
