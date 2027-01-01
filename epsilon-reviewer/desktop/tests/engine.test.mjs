import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import native from "../native.json" with { type: "json" };
import { Engine } from "../src/engine/engine.ts";
import { engineLaunch } from "../src/engine/launch.ts";

const FAKE_ENGINE = fileURLToPath(
  new URL("./fake-engine.mjs", import.meta.url),
);
const STOPPED = {
  code: "engine_failed",
  message: "The analysis engine stopped.",
};

/** 本物と同じ環境で fake-engine.mjs を起動するエンジン。launch の項目は、起動するたびに読む。 */
async function fixture(t, launch = {}) {
  const root = await mkdtemp(path.join(os.tmpdir(), "reviewer-engine-"));
  const folder = path.join(root, "engine");
  const userData = path.join(root, "利用者");
  const results = path.join(root, "結果");
  await mkdir(folder);
  let spawns = 0;
  const engine = new Engine(() => {
    spawns += 1;
    const { mode, ...changes } = launch;
    const real = engineLaunch(folder, userData, results);
    return {
      ...real,
      command: process.execPath,
      args: [FAKE_ENGINE],
      env: { ...real.env, FAKE_ENGINE: mode },
      ...changes,
    };
  });
  t.after(async () => {
    await engine.stop();
    // 子プロセスの作業フォルダーは、止まるまで消せない。
    await rm(root, { recursive: true, force: true, maxRetries: 5 });
  });
  return {
    engine,
    launch,
    folder,
    results,
    spawns: () => spawns,
    log: path.join(userData, "logs", "engine-stderr.log"),
  };
}

test("the packaged native libraries are the ones the engine is built against", async () => {
  const pom = async (module) =>
    readFile(new URL(`../../../${module}pom.xml`, import.meta.url), "utf8");
  const property = (text, name) =>
    text.match(new RegExp(`<${name}>(.+)</${name}>`))[1];
  assert.equal(native.jni, property(await pom("epsilon-base/"), "djl.version"));
  assert.equal(
    native.libtorch,
    property(await pom(""), "pytorch.native.version"),
  );
});

test("requests reach the engine over the pipes and replies come back in any order", async (t) => {
  const { engine, folder, results, spawns } = await fixture(t);
  engine.start();
  const { pid, ...environment } = await engine.request("models", {});
  assert.ok(pid);
  assert.deepEqual(environment, {
    cwd: folder,
    data: results,
    models: path.join(folder, "models", "models.json"),
  });
  const record = new Uint8Array(200_000).buffer;
  assert.deepEqual(await engine.request("importBytes", {}, record), {
    bytes: 200_000,
  });
  assert.deepEqual(
    await engine.request("result", { resultId: "r" }),
    new Uint8Array([0x1f, 0x8b, 8, 0]).buffer,
  );
  const order = [];
  await Promise.all([
    engine
      .request("job", { jobId: "slow" })
      .then((response) => order.push(response)),
    engine
      .request("job", { jobId: "unknown" })
      .catch(({ code }) => order.push(code)),
  ]);
  assert.deepEqual(order, ["job_not_found", "slow"]);
  assert.equal(spawns(), 1);
});

for (const jobId of ["crash", "garbage", "nameless failure"])
  test(`after a ${jobId} the waiting requests fail and the next one starts a new engine`, async (t) => {
    t.mock.method(console, "error", () => {});
    const { engine, spawns } = await fixture(t);
    const { pid } = await engine.request("models", {});
    const waiting = engine.request("job", { jobId: "slow" });
    const failed = assert.rejects(waiting, STOPPED);
    await assert.rejects(engine.request("job", { jobId }), STOPPED);
    await failed;
    assert.notEqual((await engine.request("models", {})).pid, pid);
    assert.equal(spawns(), 2);
  });

test("a failed start answers every request until the engine restarts", async (t) => {
  const { engine, launch, spawns } = await fixture(t, { mode: "locked" });
  const locked = { code: "data_locked", message: "The folder is in use." };
  await assert.rejects(engine.request("history", {}), locked);
  await assert.rejects(engine.request("history", {}), locked);
  assert.equal(engine.failed, true);
  assert.equal(spawns(), 1);
  launch.mode = undefined;
  await engine.restart();
  assert.equal(engine.failed, false);
  assert.ok(await engine.request("models", {}));
  assert.equal(spawns(), 2);
});

test("an engine that cannot be spawned is tried again on the next request", async (t) => {
  t.mock.method(console, "error", () => {});
  const missing = path.join(os.tmpdir(), "no-such-engine", "java.exe");
  const { engine, spawns } = await fixture(t, { command: missing });
  for (let request = 1; request <= 2; request++) {
    await assert.rejects(engine.request("models", {}), STOPPED);
    assert.equal(spawns(), request);
  }
});

test("stopping kills an engine that ignores the end of its input, and later requests are refused", async (t) => {
  const { engine, spawns } = await fixture(t, {
    mode: "stuck",
    stopGraceMs: 200,
  });
  const { pid } = await engine.request("models", {});
  await engine.stop();
  assert.throws(() => process.kill(pid, 0), { code: "ESRCH" });
  await assert.rejects(engine.request("models", {}), STOPPED);
  await engine.restart();
  await assert.rejects(engine.request("models", {}), STOPPED);
  assert.equal(spawns(), 1);
});

test("stderr is appended to the log, which starts over once it exceeds 1 MiB", async (t) => {
  const { engine, log } = await fixture(t);
  await mkdir(path.dirname(log), { recursive: true });
  await writeFile(log, "x".repeat(1024 * 1024 + 1));
  const first = await engine.request("models", {});
  await engine.restart();
  const second = await engine.request("models", {});
  assert.equal(
    await readFile(log, "utf8"),
    `started ${first.pid}\nstarted ${second.pid}\n`,
  );
});
