import assert from "node:assert/strict";
import test from "node:test";
import { useNameSetting } from "../../src/features/replay/names/useNameSetting.ts";
import { mountHook } from "./hooks.mjs";

const KEY = "epsilon-reviewer.playerNames";

/** localStorage を差し替える。storage が null なら、読み書きで例外を投げる。 */
function useStorage(storage = new Map()) {
  const fail = () => {
    throw new Error("storage is unavailable");
  };
  globalThis.localStorage = storage
    ? {
        getItem: (key) => storage.get(key) ?? null,
        setItem: (key, value) => storage.set(key, value),
        removeItem: (key) => storage.delete(key),
      }
    : { getItem: fail, setItem: fail, removeItem: fail };
  return storage;
}

test("hiding player names is kept on this device until it is turned off", async () => {
  const storage = useStorage();
  const first = await mountHook(useNameSetting);
  assert.equal(first.current.hidden, false, "names show by default");
  await first.act(() => first.current.setHidden(true));
  assert.equal(first.current.hidden, true);
  assert.equal(storage.get(KEY), "hidden");
  await first.unmount();

  useStorage(storage);
  const later = await mountHook(useNameSetting);
  assert.equal(later.current.hidden, true);
  await later.act(() => later.current.setHidden(false));
  assert.equal(later.current.hidden, false);
  assert.equal(storage.has(KEY), false);
  await later.unmount();
});

test("hiding player names works without storage for the current page", async () => {
  useStorage(null);
  const setting = await mountHook(useNameSetting);
  assert.equal(setting.current.hidden, false);
  await setting.act(() => setting.current.setHidden(true));
  assert.equal(setting.current.hidden, true);
  await setting.unmount();
});
