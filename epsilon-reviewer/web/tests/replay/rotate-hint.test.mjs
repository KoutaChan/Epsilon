import test from "node:test";
import assert from "node:assert/strict";
import { useRotateHint } from "../../src/features/replay/screen/useRotateHint.ts";
import { mountHook } from "./hooks.mjs";

const KEY = "epsilon-reviewer.rotateHint";

/** 指で触る端末かどうかと、localStorage を差し替える。storage が null なら、読み書きで例外を投げる。 */
function environment(touch, storage = new Map()) {
  const listeners = new Set();
  const query = {
    get matches() {
      return touch;
    },
    addEventListener: (_, listener) => listeners.add(listener),
    removeEventListener: (_, listener) => listeners.delete(listener),
  };
  globalThis.matchMedia = (media) => {
    assert.equal(media, "(pointer: coarse)");
    return query;
  };
  const fail = () => {
    throw new Error("storage is unavailable");
  };
  globalThis.localStorage = storage
    ? {
        getItem: (key) => storage.get(key) ?? null,
        setItem: (key, value) => storage.set(key, value),
      }
    : { getItem: fail, setItem: fail };
  return {
    storage,
    listeners,
    /** 端末の入力の種類が変わったことを知らせる。 */
    setTouch(next) {
      touch = next;
      for (const listener of listeners) listener();
    },
  };
}

test("the rotate hint shows only for a touch device holding the table in portrait", async () => {
  environment(true);
  const portrait = await mountHook(useRotateHint, true);
  assert.equal(portrait.current.visible, true);
  await portrait.render(false);
  assert.equal(
    portrait.current.visible,
    false,
    "a landscape table needs no hint",
  );
  await portrait.unmount();

  const env = environment(false);
  const mouse = await mountHook(useRotateHint, true);
  assert.equal(
    mouse.current.visible,
    false,
    "a narrow mouse window is not a phone",
  );
  await mouse.act(() => env.setTouch(true));
  assert.equal(mouse.current.visible, true);
  await mouse.unmount();
  assert.equal(env.listeners.size, 0);
});

test("dismissing the rotate hint keeps it closed on this device", async () => {
  const env = environment(true);
  const first = await mountHook(useRotateHint, true);
  await first.act(() => first.current.dismiss());
  assert.equal(first.current.visible, false);
  assert.equal(env.storage.get(KEY), "dismissed");
  await first.unmount();

  environment(true, env.storage);
  const later = await mountHook(useRotateHint, true);
  assert.equal(later.current.visible, false);
  await later.unmount();
});

test("the rotate hint works without storage and closes for the current page", async () => {
  environment(true, null);
  const hint = await mountHook(useRotateHint, true);
  assert.equal(hint.current.visible, true);
  await hint.act(() => hint.current.dismiss());
  assert.equal(hint.current.visible, false);
  await hint.unmount();
});
