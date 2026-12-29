import { RECORD_SIZE_LIMIT } from "@epsilon-reviewer/protocol/commands";
import assert from "node:assert/strict";
import test from "node:test";
import { desktopOf, sendThrough } from "../src/client/bridge.ts";
import { createClient } from "../src/client/client.ts";
import { ApiError } from "../src/client/errors.ts";
import { sendHttp } from "../src/client/http.ts";

const id = "82b7a497-06a6-42a1-8700-8b4b65e83273";
const query = { round: 1, eventIndex: 40, seat: 2, edits: { honba: 3 } };
const record = new File(["<mjloggm/>"], "game.xml");
const failsWith = (code) => (error) =>
  error instanceof ApiError && error.code === code;

/** fetch を差し替え、送られた要求を返す。 */
function stubFetch(t, respond) {
  const requests = [];
  t.mock.method(globalThis, "fetch", async (path, init) => {
    requests.push({ path, ...init });
    return respond(init);
  });
  return requests;
}

/** 呼び出しを calls に残す、デスクトップ版のブリッジ。 */
function stubBridge(overrides = {}) {
  const calls = [];
  const settings = { resultsDirectory: "C:\\結果", language: "ja" };
  return {
    calls,
    async invoke(...call) {
      calls.push(call);
      return { ok: true, response: { recordId: id } };
    },
    pathForFile: (file) => file.path ?? "",
    settings: async () => ({ ok: true, value: settings }),
    setLanguage: async (language) => ({
      ok: true,
      value: { ...settings, language },
    }),
    exportResult: async () => ({ ok: true, value: { saved: true } }),
    ...overrides,
  };
}

test("a request goes to its route with the owner cookie and the fields that are not in the path", async (t) => {
  const requests = stubFetch(t, () => Response.json({}));
  await sendHttp("scenario", { resultId: id, ...query });
  await sendHttp("sharedScenario", { resultId: id, ...query });
  await sendHttp("cancelJob", { jobId: "a/b" });
  await sendHttp("importBytes", {}, { body: record });
  const json = { "Content-Type": "application/json" };
  const binary = { "Content-Type": "application/octet-stream" };
  const common = { method: "POST", signal: undefined };
  assert.deepEqual(requests, [
    {
      ...common,
      path: `/api/results/${id}/scenario`,
      credentials: "same-origin",
      headers: json,
      body: JSON.stringify(query),
    },
    {
      ...common,
      path: `/api/shares/${id}/scenario`,
      credentials: "omit",
      headers: json,
      body: JSON.stringify(query),
    },
    {
      ...common,
      path: "/api/jobs/a%2Fb/cancel",
      credentials: "same-origin",
    },
    {
      ...common,
      path: "/api/records",
      credentials: "same-origin",
      headers: binary,
      body: record,
    },
  ]);
});

test("a response is read as the command declares it", async (t) => {
  const replies = [
    Response.json({ results: [] }),
    new Response(null, { status: 204 }),
    new Response("gz"),
  ];
  stubFetch(t, () => replies.shift());
  assert.deepEqual(await sendHttp("history", {}), { results: [] });
  assert.equal(await sendHttp("deleteResult", { resultId: id }), undefined);
  const file = await sendHttp("downloadResult", { resultId: id });
  assert.equal(await file.text(), "gz");
});

for (const [name, respond, code, message] of [
  [
    "an error envelope",
    () =>
      Response.json(
        { error: { code: "queue_full", message: "Too many analyses." } },
        { status: 429 },
      ),
    "queue_full",
    "Too many analyses.",
  ],
  [
    "an unknown error code",
    () => Response.json({ error: { code: "teapot" } }, { status: 418 }),
    "invalid_response",
    "Unreadable response with HTTP status 418.",
  ],
  [
    "an error page",
    () => new Response("<html>", { status: 502 }),
    "invalid_response",
    "Unreadable response with HTTP status 502.",
  ],
  [
    "an unreadable success",
    () => new Response("<html>"),
    "invalid_response",
    "Unreadable response with HTTP status 200.",
  ],
  [
    "a network failure",
    () => {
      throw new TypeError("fetch failed");
    },
    "connection_failed",
    "Could not connect to the reviewer.",
  ],
])
  test(`${name} becomes an ApiError`, async (t) => {
    stubFetch(t, respond);
    await assert.rejects(
      sendHttp("history", {}),
      (error) => failsWith(code)(error) && error.message === message,
    );
  });

test("an aborted request rejects with the abort reason on both transports", async (t) => {
  const controller = new AbortController();
  const reason = new Error("left the screen");
  stubFetch(t, () => {
    controller.abort(reason);
    throw reason;
  });
  const options = { signal: controller.signal };
  await assert.rejects(sendHttp("history", {}, options), reason);
  const bridge = stubBridge();
  await assert.rejects(sendThrough(bridge)("history", {}, options), reason);
  assert.deepEqual(bridge.calls, []);
});

test("the bridge gets the whole request, and the record as an ArrayBuffer", async () => {
  const bridge = stubBridge();
  const send = sendThrough(bridge);
  const request = { resultId: id, ...query };
  assert.deepEqual(await send("scenario", request), { recordId: id });
  await send("importBytes", {}, { body: record });
  assert.deepEqual(bridge.calls, [
    ["scenario", request, undefined],
    ["importBytes", {}, await record.arrayBuffer()],
  ]);
});

test("a document crosses the bridge as gzip", async () => {
  const reply = (body) =>
    sendThrough(stubBridge({ invoke: async () => ({ ok: true, body }) }));
  const zipped = new Blob(['{"format":7}'])
    .stream()
    .pipeThrough(new CompressionStream("gzip"));
  const body = await new Response(zipped).arrayBuffer();
  assert.deepEqual(await reply(body)("result", { resultId: id }), {
    format: 7,
  });
  for (const broken of [undefined, new ArrayBuffer(4)])
    await assert.rejects(
      reply(broken)("result", { resultId: id }),
      failsWith("invalid_response"),
    );
});

test("a refusal of the bridge becomes an ApiError", async () => {
  const refuse = async () => ({
    ok: false,
    error: { code: "analysis_active", message: "An analysis is running." },
  });
  const bridge = stubBridge({ invoke: refuse, settings: refuse });
  const refused = failsWith("analysis_active");
  await assert.rejects(sendThrough(bridge)("history", {}), refused);
  await assert.rejects(desktopOf(bridge).settings(), refused);
});

test("a record file is imported by its path when it has one, and never above the size limit", async () => {
  const sent = [];
  const send = async (...call) => sent.push(call);
  const desktop = desktopOf(stubBridge());
  const file = Object.assign(new File(["{}"], "game.json"), {
    path: "C:\\game.json",
  });
  await createClient(send, desktop).importFile(file);
  await createClient(send, desktop).importFile(record);
  await createClient(send, null).importFile(file);
  assert.deepEqual(sent, [
    ["importFile", { path: "C:\\game.json" }],
    ["importBytes", {}, { body: record }],
    ["importBytes", {}, { body: file }],
  ]);
  await assert.rejects(
    createClient(send, null).importFile({ size: RECORD_SIZE_LIMIT + 1 }),
    failsWith("record_too_large"),
  );
  assert.equal(sent.length, 3);
});

test("an export is a download on the web and a save dialog on the desktop", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const link = { click: t.mock.fn() };
  globalThis.document = { createElement: () => link };
  t.after(() => delete globalThis.document);
  t.mock.method(URL, "createObjectURL", () => "blob:result");
  const revoke = t.mock.method(URL, "revokeObjectURL", () => {});
  const web = createClient(async () => new Blob(["gz"]), null);
  assert.equal(await web.exportResult(id), "downloaded");
  assert.equal(link.href, "blob:result");
  assert.match(link.download, new RegExp(id));
  assert.equal(link.click.mock.callCount(), 1);
  t.mock.timers.tick(60_000);
  assert.deepEqual(revoke.mock.calls[0].arguments, ["blob:result"]);

  for (const [saved, outcome] of [
    [true, "saved"],
    [false, "cancelled"],
  ]) {
    const bridge = stubBridge({
      exportResult: async () => ({ ok: true, value: { saved } }),
    });
    const desktop = createClient(sendThrough(bridge), desktopOf(bridge));
    assert.equal(await desktop.exportResult(id), outcome);
  }
});
