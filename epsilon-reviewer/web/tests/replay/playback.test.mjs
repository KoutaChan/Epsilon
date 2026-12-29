import assert from "node:assert/strict";
import test from "node:test";
import {
  playbackReducer,
  playbackStart,
} from "../../src/replay/document/playback.ts";
import { wheelListener } from "../../src/replay/playback/usePlaybackInput.ts";

const POSITIONS = [
  "table",
  "table",
  "round-result",
  "table",
  "round-result",
  "match-result",
].map((stage) => ({ stage }));

/** 始めの状態に操作を順に当てた後の状態。 */
function play(index, ...actions) {
  const { playing, animateDraw, ...state } = actions.reduce(
    playbackReducer(POSITIONS),
    {
      index,
      seat: 0,
      reveal: true,
      playing: false,
      animateDraw: false,
    },
  );
  return { ...state, playing, animateDraw };
}
const NEXT = { type: "step", delta: 1 };
const PREVIOUS = { type: "step", delta: -1 };
const TICK = { type: "tick" };
const toggle = (fromResults) => ({ type: "toggle", fromResults });

test("steps walk every position between the first and the last and stop the playback", () => {
  assert.equal(play(0, PREVIOUS).index, 0);
  assert.equal(play(0, ...Array(9).fill(NEXT)).index, 5);
  assert.equal(play(3, PREVIOUS).index, 2);
  assert.equal(play(0, toggle(false), NEXT).playing, false);
});

test("the playback stops at a result, and goes on into the next round only where the controls stay on results", () => {
  const settled = play(0, toggle(false), TICK, TICK, TICK);
  assert.deepEqual([settled.index, settled.playing], [2, false]);
  assert.equal(play(2, toggle(false)).playing, false);
  const resumed = play(2, toggle(true));
  assert.deepEqual([resumed.index, resumed.playing], [3, true]);
  assert.deepEqual(
    [4, 5].map((index) => playbackStart(POSITIONS, index, true)),
    [null, null],
  );
});

test("a drawn tile moves only when a step or a tick arrives on the table", () => {
  assert.equal(play(0, NEXT).animateDraw, true);
  assert.equal(play(0, NEXT, toggle(false)).animateDraw, true);
  for (const actions of [
    [NEXT, NEXT],
    [NEXT, PREVIOUS],
    [{ type: "go", index: 1 }],
    [NEXT, { type: "seat", seat: 2 }],
    [NEXT, { type: "reveal", reveal: false }],
  ])
    assert.equal(play(0, ...actions).animateDraw, false);
});

test("going to a position and changing the seat keep the rest of the view", () => {
  assert.deepEqual(
    play(
      0,
      { type: "seat", seat: 2 },
      { type: "reveal", reveal: false },
      { type: "go", index: 4 },
    ),
    {
      index: 4,
      seat: 2,
      reveal: false,
      playing: false,
      animateDraw: false,
    },
  );
});

// wheelListener は、イベントの対象が操作できる要素の中かを Element で見分ける。
globalThis.Element = class {};

/** 結果の画面の、中を送れる欄。 */
const resultBox = (height, content) => {
  const box = { scrollTop: 0, clientHeight: height, scrollHeight: content };
  const target = Object.assign(new Element(), {
    closest: (selector) =>
      selector.split(",").includes(".em-outcome-scroll") ? box : null,
  });
  return { box, target };
};

/** ホイールのイベントを順に送ったときの、動いた向き。 */
function turn(events, target = null) {
  const moves = [];
  const listen = wheelListener((delta) => moves.push(delta));
  for (const [deltaY, timeStamp, deltaMode = 0] of events)
    listen({
      deltaX: 0,
      deltaY,
      timeStamp,
      deltaMode,
      target,
      preventDefault() {},
    });
  return moves;
}
const every = (count, gap, deltaY, start = 0) =>
  Array.from({ length: count }, (_, index) => [deltaY, start + index * gap]);

test("a notch of a wheel moves one position, and a swipe moves by its distance", () => {
  assert.deepEqual(turn(every(4, 30, 100)), [1, 1, 1, 1]);
  // ページを拡大すると 1 刻みの量は小さくなり、行で数えるブラウザーは 1 刻みを 3 行で送る。
  assert.deepEqual(turn(every(3, 30, -80)), [-1, -1, -1]);
  assert.deepEqual(
    turn([
      [3, 0, 1],
      [3, 30, 1],
    ]),
    [1, 1],
  );
  // 120px。始めに 1 つ、その後は 50px ごとに 1 つ。
  assert.deepEqual(turn(every(40, 8, 3)), [1, 1, 1]);
  // 間が空けばすぐ動き、続けて向きを変えると、その向きの量がたまるまで動かない。
  assert.deepEqual(
    turn([[3, 0], [3, 1000], ...every(16, 8, -3, 1008)]),
    [1, 1],
  );
  assert.deepEqual(turn([[3, 0], ...every(17, 8, -3, 8)]), [1, -1]);
});

test("a result that does not fit scrolls first, and a new turn at its end moves on", () => {
  assert.deepEqual(turn([[100, 0]], resultBox(400, 400).target), [1]);
  const moves = [];
  const listen = wheelListener((delta) => moves.push(delta));
  const { box, target } = resultBox(300, 600);
  const send = (deltaY, timeStamp) =>
    listen({
      deltaX: 0,
      deltaY,
      timeStamp,
      deltaMode: 0,
      target,
      preventDefault() {},
    });
  send(100, 0);
  box.scrollTop = 300;
  // 欄を送った慣性では、端に着いても動かない。
  for (const [deltaY, time] of every(10, 30, 100, 30)) send(deltaY, time);
  assert.deepEqual(moves, []);
  send(100, 1000);
  assert.deepEqual(moves, [1]);
});
