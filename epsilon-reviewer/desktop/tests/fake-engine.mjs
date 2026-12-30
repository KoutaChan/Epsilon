// 試験で Java の代わりに動く子プロセス。protocol/stdio.ts のフレームで応答する。
//   FAKE_ENGINE=locked  起動の失敗（data_locked）を知らせて終わる
//   FAKE_ENGINE=stuck   stdin が閉じても終わらない
import { encodeFrame, readFrames } from "../src/engine/frames.ts";

const { FAKE_ENGINE, EPSILON_REVIEWER_DATA, EPSILON_REVIEWER_MODELS } =
  process.env;

function send(header, body) {
  for (const chunk of encodeFrame(header, body)) process.stdout.write(chunk);
}

const answers = {
  models: ({ id }) =>
    send({
      id,
      ok: true,
      response: {
        pid: process.pid,
        cwd: process.cwd(),
        data: EPSILON_REVIEWER_DATA,
        models: EPSILON_REVIEWER_MODELS,
      },
    }),
  importBytes: ({ id }, body) =>
    send({ id, ok: true, response: { bytes: body.byteLength } }),
  result: ({ id }) =>
    send({ id, ok: true }, new Uint8Array([0x1f, 0x8b, 8, 0]).buffer),
  job: ({ id, request }) => {
    if (request.jobId === "crash") process.exit(3);
    if (request.jobId === "garbage") process.stdout.write("not a frame");
    if (request.jobId === "nameless failure") send({ id, ok: false });
    if (request.jobId === "slow")
      setTimeout(() => send({ id, ok: true, response: "slow" }), 100);
    if (request.jobId === "unknown")
      send({
        id,
        ok: false,
        error: { code: "job_not_found", message: "No such job." },
      });
  },
};

if (FAKE_ENGINE === "locked") {
  send({
    event: "failed",
    error: { code: "data_locked", message: "The folder is in use." },
  });
} else {
  process.stderr.write(`started ${process.pid}\n`);
  send({ event: "ready" });
  for await (const { header, body } of readFrames(process.stdin))
    answers[header.command](header, body);
  if (FAKE_ENGINE === "stuck") setInterval(() => {}, 1000);
}
