import { JOB_POLL_INTERVAL_MS } from "@epsilon-reviewer/protocol/commands";
import assert from "node:assert/strict";
import { setImmediate } from "node:timers/promises";
import test from "node:test";
import { followJob } from "../src/owner/analysis/followJob.ts";

const { signal } = new AbortController();

test("a job is asked until it ends, and its document is read once it is complete", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const jobs = [
    { status: "queued" },
    { status: "saving" },
    { status: "completed", resultId: "r1" },
  ];
  const sent = [];
  const send = async (command, request) => {
    sent.push([command, request]);
    return command === "job" ? jobs[sent.length - 1] : { format: 7 };
  };
  const reported = [];
  const result = followJob(
    send,
    "j1",
    false,
    (job) => reported.push(job),
    signal,
  );
  await setImmediate();
  assert.equal(sent.length, 1);
  t.mock.timers.tick(JOB_POLL_INTERVAL_MS);
  await setImmediate();
  t.mock.timers.tick(JOB_POLL_INTERVAL_MS);
  assert.deepEqual(await result, { format: 7 });
  assert.deepEqual(reported, jobs);
  assert.deepEqual(sent, [
    ["job", { jobId: "j1" }],
    ["job", { jobId: "j1" }],
    ["job", { jobId: "j1" }],
    ["result", { resultId: "r1" }],
  ]);
});

test("a cancelled job is asked to stop once, and a job that did not complete leaves no document", async () => {
  for (const [cancel, command, status] of [
    [true, "cancelJob", "cancelled"],
    [false, "job", "failed"],
  ]) {
    const sent = [];
    const send = async (command) => {
      sent.push(command);
      return { status };
    };
    assert.equal(await followJob(send, "j1", cancel, () => {}, signal), null);
    assert.deepEqual(sent, [command]);
  }
});
