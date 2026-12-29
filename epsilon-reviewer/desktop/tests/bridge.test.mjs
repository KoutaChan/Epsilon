import { ApiError } from "@epsilon-reviewer/protocol/errors";
import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { bridgeHandlers, replyOf } from "../src/bridge.ts";
import { SettingsStore } from "../src/settings.ts";

const LANGUAGES = new Map([
  ["ja", {}],
  ["en", {}],
]);

/** 呼ばれた操作を calls に残すエンジンと、決めた答えを返すダイアログにつないだブリッジ。 */
async function fixture(t, answers = {}) {
  const directory = await mkdtemp(path.join(os.tmpdir(), "reviewer-bridge-"));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const settings = new SettingsStore(
    path.join(directory, "settings.json"),
    { resultsDirectory: path.join(directory, "結果"), language: "ja" },
    (id) => LANGUAGES.has(id),
  );
  const engine = {
    calls: [],
    restarts: 0,
    failed: false,
    async request(command, ...rest) {
      this.calls.push([command, ...rest]);
      return answers[command]?.(...rest);
    },
    async restart() {
      this.restarts += 1;
    },
  };
  const dialogs = {
    chosen: null,
    opened: [],
    whileOpen() {},
    async chooseDirectory(current) {
      this.opened.push(current);
      this.whileOpen();
      return this.chosen;
    },
    async chooseExportFile(name) {
      this.opened.push(name);
      return this.chosen;
    },
  };
  const bridge = bridgeHandlers(engine, settings, LANGUAGES, dialogs);
  return { directory, settings, engine, dialogs, bridge };
}

test("the renderer can only call the commands it is allowed to", async (t) => {
  const { engine, bridge } = await fixture(t, {
    history: () => ({ results: [] }),
  });
  assert.deepEqual(await bridge.invoke("history", {}), { results: [] });
  const bytes = new ArrayBuffer(3);
  await bridge.invoke("importBytes", {}, bytes);
  assert.deepEqual(engine.calls, [
    ["history", {}, undefined],
    ["importBytes", {}, bytes],
  ]);
  const refused = { code: "invalid_request" };
  for (const command of ["exportResult", "downloadResult", "toString", 7])
    await assert.rejects(bridge.invoke(command, {}), refused);
  await assert.rejects(
    bridge.invoke("importBytes", {}, new Uint8Array(2)),
    refused,
  );
  assert.equal(engine.calls.length, 2);
});

test("the results folder changes only when no analysis is running", async (t) => {
  let status = "running";
  const { directory, settings, engine, dialogs, bridge } = await fixture(t, {
    startAnalysis: () => ({ jobId: "j1", status: "queued" }),
    job: () => {
      if (status === "gone")
        throw new ApiError("job_not_found", "No such job.");
      return { jobId: "j1", status };
    },
  });
  await bridge.invoke("startAnalysis", {});
  await assert.rejects(bridge.chooseResultsDirectory(), {
    code: "analysis_active",
  });
  assert.deepEqual(engine.calls.at(-1), ["job", { jobId: "j1" }]);
  assert.deepEqual(dialogs.opened, []);
  for (status of ["completed", "gone"]) {
    dialogs.chosen = path.join(directory, status);
    assert.equal(await bridge.chooseResultsDirectory(), dialogs.chosen);
    assert.equal(settings.value.resultsDirectory, dialogs.chosen);
  }
  assert.equal(engine.restarts, 2);

  // フォルダーを選んでいる間に始まった解析も、止めない。
  dialogs.whileOpen = () => (status = "running");
  dialogs.chosen = directory;
  await assert.rejects(bridge.chooseResultsDirectory(), {
    code: "analysis_active",
  });
  assert.equal(engine.restarts, 2);
  assert.notEqual(settings.value.resultsDirectory, directory);
});

test("keeping the results folder restarts the engine only after a failed start", async (t) => {
  const { settings, engine, dialogs, bridge } = await fixture(t);
  const { resultsDirectory } = settings.value;
  for (const [chosen, failed, restarted] of [
    [null, true, null],
    [resultsDirectory, false, null],
    [resultsDirectory, true, resultsDirectory],
  ]) {
    dialogs.chosen = chosen;
    engine.failed = failed;
    engine.restarts = 0;
    assert.equal(await bridge.chooseResultsDirectory(), restarted);
    assert.equal(engine.restarts, restarted === null ? 0 : 1);
  }
  assert.equal(settings.value.resultsDirectory, resultsDirectory);
});

test("a language is saved only when it exists", async (t) => {
  const { bridge } = await fixture(t);
  await bridge.setLanguage("en");
  await assert.rejects(bridge.setLanguage("../ja"), {
    code: "invalid_request",
  });
  assert.equal((await bridge.settings()).language, "en");
});

test("a result is written to the file chosen in the save dialog", async (t) => {
  const { engine, dialogs, bridge } = await fixture(t);
  assert.equal(await bridge.exportResult("r1"), false);
  assert.deepEqual(dialogs.opened, ["r1.epsilon-reviewer.json.gz"]);
  dialogs.chosen = path.resolve("r1.json.gz");
  assert.equal(await bridge.exportResult("r1"), true);
  assert.deepEqual(engine.calls, [
    ["exportResult", { resultId: "r1", path: dialogs.chosen }],
  ]);
});

test("a failure crosses the bridge as a value with its code", async (t) => {
  const log = t.mock.method(console, "error", () => {});
  assert.deepEqual(await replyOf(async () => 3), { ok: true, value: 3 });
  const refused = async () => {
    throw new ApiError("busy", "Try again.");
  };
  assert.deepEqual(await replyOf(refused), {
    ok: false,
    error: { code: "busy", message: "Try again." },
  });
  assert.equal(log.mock.callCount(), 0);
  const broken = async () => {
    throw new Error("disk full");
  };
  assert.deepEqual(await replyOf(broken), {
    ok: false,
    error: { code: "operation_failed", message: "Error: disk full" },
  });
  assert.equal(log.mock.callCount(), 1);
});
