import assert from "node:assert/strict";
import test from "node:test";
import { useRotateHint } from "../../src/replay/layout/useRotateHint.ts";
import { mountHook } from "./hooks.mjs";

test("the rotate hint shows on a touch device in portrait until it is dismissed", async () => {
  let touch = false;
  const listeners = new Set();
  globalThis.matchMedia = (media) => {
    assert.equal(media, "(pointer: coarse)");
    return {
      matches: touch,
      addEventListener: (_, listener) => listeners.add(listener),
      removeEventListener: (_, listener) => listeners.delete(listener),
    };
  };
  const hint = await mountHook(useRotateHint, true);
  assert.equal(hint.current.visible, false, "a mouse window is not a phone");
  await hint.act(() => {
    touch = true;
    for (const listener of listeners) listener();
  });
  assert.equal(hint.current.visible, true);
  await hint.render(false);
  assert.equal(hint.current.visible, false, "a landscape table needs no hint");
  await hint.render(true);
  await hint.act(() => hint.current.dismiss());
  assert.equal(hint.current.visible, false);
  await hint.unmount();
  assert.equal(listeners.size, 0);
});
