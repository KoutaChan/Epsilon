import {
  FRAME_BODY_LIMIT,
  FRAME_HEADER_LIMIT,
} from "@epsilon-reviewer/protocol/stdio";
import assert from "node:assert/strict";
import { test } from "node:test";
import { encodeFrame, readFrames } from "../src/engine/frames.ts";

const FRAMES = [
  {
    header: { id: 1, ok: true, response: ["東家", "南家"] },
    body: new Uint8Array([1, 2, 250]).buffer,
  },
  { header: { event: "ready" }, body: new ArrayBuffer(0) },
];
const BYTES = Buffer.concat(
  FRAMES.flatMap(({ header, body }) => encodeFrame(header, body)),
);

async function decode(...chunks) {
  const frames = [];
  for await (const frame of readFrames(ReadableStream.from(chunks)))
    frames.push(frame);
  return frames;
}

const length = (value) => {
  const bytes = Buffer.alloc(4);
  bytes.writeUInt32BE(value);
  return bytes;
};

test("frames are read whole wherever the chunks are cut", async () => {
  for (let cut = 0; cut <= BYTES.length; cut++)
    assert.deepEqual(
      await decode(BYTES.subarray(0, cut), BYTES.subarray(cut)),
      FRAMES,
    );
  assert.deepEqual(
    await decode(...[...BYTES].map((byte) => Buffer.of(byte))),
    FRAMES,
  );
});

test("an empty body is never written on its own", () => {
  assert.equal(encodeFrame({ id: 1 }).length, 1);
  assert.equal(encodeFrame({ id: 1 }, new ArrayBuffer(0)).length, 1);
  assert.equal(encodeFrame({ id: 1 }, new ArrayBuffer(1)).length, 2);
});

test("a frame over the limits is not written", () => {
  const text = "x".repeat(FRAME_HEADER_LIMIT);
  assert.throws(() => encodeFrame({ text }), RangeError);
  const body = new ArrayBuffer(FRAME_BODY_LIMIT + 1);
  assert.throws(() => encodeFrame({}, body), RangeError);
});

for (const [name, chunk, error] of [
  ["cut short", BYTES.subarray(0, 20), /ended inside a frame/],
  ["with an oversized header", length(FRAME_HEADER_LIMIT + 1), RangeError],
  [
    "with an oversized body",
    Buffer.concat([length(2), Buffer.from("{}"), length(FRAME_BODY_LIMIT + 1)]),
    RangeError,
  ],
  [
    "whose header is not JSON",
    Buffer.concat([length(2), Buffer.from("{{"), length(0)]),
    SyntaxError,
  ],
])
  test(`a frame ${name} cannot be read`, () =>
    assert.rejects(decode(chunk), error));
