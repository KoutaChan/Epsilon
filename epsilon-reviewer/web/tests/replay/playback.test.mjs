import assert from "node:assert/strict";
import test from "node:test";
import { decodeResult } from "../../src/features/replay/model/decodeResult.ts";
import {
  playbackReducer,
  playbackStart,
} from "../../src/features/replay/model/playback.ts";
import { buildTimelines } from "../../src/features/replay/model/timeline.ts";
import { usePlayback } from "../../src/features/replay/playback/usePlayback.ts";
import { usePlaybackMenu } from "../../src/features/replay/playback/usePlaybackMenu.ts";
import { event, hora, resultDocument, round } from "./fixtures.mjs";
import { mountHook } from "./hooks.mjs";

const initial = {
  roundIndex: 0,
  stepIndex: 0,
  seat: 2,
  reveal: true,
  playing: false,
  animateDraw: false,
};

function makeRound(kinds) {
  return round(
    kinds.map((kind) =>
      kind === "hora"
        ? event(kind, { actor: 0, outcome: hora(0, 0) })
        : kind === "ryukyoku"
          ? event(kind, { outcome: { type: "ryukyoku" } })
          : event(
              kind,
              kind === "tsumo" || kind === "dahai" ? { actor: 0 } : {},
            ),
    ),
  );
}
const model = decodeResult(
  resultDocument([
    makeRound(["start_kyoku", "tsumo", "dahai", "hora", "end_kyoku"]),
    makeRound(["start_kyoku", "tsumo", "dahai", "ryukyoku", "end_kyoku"]),
    makeRound(["start_kyoku", "tsumo", "hora", "end_kyoku", "end_game"]),
  ]),
);
const timelines = buildTimelines(model);
const step = (state, delta, automatic = false) =>
  playbackReducer(state, { type: "step", delta, timelines, automatic });

function location(state) {
  return [
    state.roundIndex,
    state.stepIndex,
    timelines[state.roundIndex][state.stepIndex].kind,
  ];
}

test("manual navigation stops at the beginning and pauses playback", () => {
  const previous = step({ ...initial, playing: true }, -1);
  assert.equal(previous.stepIndex, 0);
  assert.equal(previous.playing, false);
  assert.equal(previous.animateDraw, false);
  const next = step(initial, 1);
  assert.equal(next.stepIndex, 1);
  assert.equal(next.animateDraw, true);
});

test("manual next enters the next recorded round and previous returns to its settlement", () => {
  const settlement = { ...initial, stepIndex: 3, reveal: false };
  const next = step(settlement, 1);
  assert.deepEqual(location(next), [1, 0, "table"]);
  assert.equal(next.seat, 2);
  assert.equal(next.reveal, false);
  assert.equal(next.playing, false);
  const previous = step(next, -1);
  assert.deepEqual(location(previous), [0, 3, "round-result"]);
  assert.equal(previous.animateDraw, false);
});

test("automatic playback pauses on every settlement and cannot start from result screens", () => {
  for (const roundIndex of [0, 1, 2]) {
    const settlementIndex = timelines[roundIndex].findIndex(
      (position) => position.kind === "round-result",
    );
    const settlement = step(
      { ...initial, roundIndex, stepIndex: settlementIndex - 1, playing: true },
      1,
      true,
    );
    assert.deepEqual(location(settlement), [
      roundIndex,
      settlementIndex,
      "round-result",
    ]);
    assert.equal(settlement.playing, false);
    assert.equal(settlement.animateDraw, false);
    assert.equal(
      playbackReducer(settlement, { type: "play", timelines }).playing,
      false,
    );
    assert.deepEqual(location(step(settlement, 1, true)), location(settlement));
  }
});

test("playback can resume after manually continuing into the next round", () => {
  const nextRound = step({ ...initial, stepIndex: 3 }, 1);
  const playing = playbackReducer(nextRound, { type: "play", timelines });
  assert.equal(playing.playing, true);
  const nextDraw = step(playing, 1, true);
  assert.deepEqual(location(nextDraw), [1, 1, "table"]);
  assert.equal(nextDraw.playing, true);
  assert.equal(nextDraw.animateDraw, true);
});

test("the final round settlement leads to a distinct match result and supports returning", () => {
  const finalSettlement = { ...initial, roundIndex: 2, stepIndex: 2 };
  const matchResult = step(finalSettlement, 1);
  assert.deepEqual(location(matchResult), [2, 3, "match-result"]);
  assert.equal(matchResult.playing, false);
  assert.equal(matchResult.animateDraw, false);
  assert.deepEqual(location(step(matchResult, 1)), location(matchResult));
  assert.equal(
    playbackReducer(matchResult, { type: "play", timelines }).playing,
    false,
  );
  assert.deepEqual(location(step(matchResult, -1)), location(finalSettlement));
  assert.deepEqual(location(step(step(matchResult, -1), -1)), [2, 1, "table"]);
});

test("playback started from a settlement whose result screen keeps the controls continues from the next round", () => {
  const play = (state) =>
    playbackReducer(state, { type: "play", timelines, fromResults: true });
  const settlement = {
    ...initial,
    stepIndex: 3,
    reveal: false,
    animateDraw: true,
  };
  const playing = play(settlement);
  assert.deepEqual(location(playing), [1, 0, "table"]);
  assert.equal(playing.playing, true);
  assert.equal(playing.animateDraw, false);
  assert.equal(playing.seat, 2);
  assert.equal(playing.reveal, false);
  const nextDraw = step(playing, 1, true);
  assert.deepEqual(location(nextDraw), [1, 1, "table"]);
  assert.equal(nextDraw.playing, true);
  const paused = play(playing);
  assert.deepEqual(location(paused), location(playing));
  assert.equal(paused.playing, false);
  // 卓の位置では、今の位置から始める。
  const table = play({ ...initial, stepIndex: 1, animateDraw: true });
  assert.deepEqual(location(table), [0, 1, "table"]);
  assert.equal(table.playing, true);
  assert.equal(table.animateDraw, true);
  assert.deepEqual(playbackStart(timelines, 0, 3, true), {
    roundIndex: 1,
    stepIndex: 0,
  });
  assert.equal(playbackStart(timelines, 0, 3), null);
  // 最後の局の精算の次は対局の結果で、対局の結果の先には何も無いので、どちらからも始めない。
  for (const stepIndex of [2, 3]) {
    const result = { ...initial, roundIndex: 2, stepIndex };
    assert.equal(playbackStart(timelines, 2, stepIndex, true), null);
    assert.deepEqual(play(result), result);
  }
});

test("the play button works on a settlement only when the result screen keeps the controls", async (t) => {
  const hook = await mountHook(
    (controlsOnResults) => usePlayback(model, timelines, 2, controlsOnResults),
    true,
  );
  t.after(hook.unmount);
  await hook.act(() =>
    hook.current.dispatch({ type: "jump", roundIndex: 0, stepIndex: 3 }),
  );
  assert.equal(hook.current.stage, "round-result");
  assert.equal(hook.current.canPlay, true);
  await hook.render(false);
  assert.equal(hook.current.controlsOnResults, false);
  assert.equal(hook.current.canPlay, false);
  await hook.act(() => hook.current.togglePlay());
  assert.deepEqual(location(hook.current), [0, 3, "round-result"]);
  assert.equal(hook.current.playing, false);
  await hook.render(true);
  await hook.act(() => hook.current.togglePlay());
  assert.deepEqual(location(hook.current), [1, 0, "table"]);
  assert.equal(hook.current.playing, true);
  await hook.act(() => hook.current.togglePlay());
  assert.equal(hook.current.playing, false);
  await hook.act(() =>
    hook.current.dispatch({ type: "jump", roundIndex: 2, stepIndex: 2 }),
  );
  assert.equal(hook.current.canPlay, false);
  assert.equal(hook.current.canNext, true);
});

test("the playback menus stay open on result screens only when the result screen keeps the controls", async (t) => {
  for (const controlsOnResults of [true, false]) {
    const elements = {
      root: { current: { addEventListener() {}, removeEventListener() {} } },
      playback: { current: null },
    };
    const playback = (stage) => ({
      stage,
      controlsOnResults,
      dispatch() {},
      move() {},
      togglePlay() {},
    });
    const hook = await mountHook(
      (value) => usePlaybackMenu(elements, value),
      playback("table"),
    );
    t.after(hook.unmount);
    await hook.act(() =>
      hook.current.toggle("round")({
        preventDefault() {},
        currentTarget: { focus() {} },
      }),
    );
    assert.equal(hook.current.open, "round");
    await hook.render(playback("round-result"));
    assert.equal(hook.current.open, controlsOnResults ? "round" : null);
  }
});

test("a full match walks forward and backward through each recorded position exactly once", () => {
  const expected = timelines.flatMap((positions, roundIndex) =>
    positions.map((position, stepIndex) => [
      roundIndex,
      stepIndex,
      position.kind,
    ]),
  );
  let state = initial;
  const forward = [location(state)];
  for (let count = 1; count < expected.length; count++) {
    state = step(state, 1);
    forward.push(location(state));
  }
  assert.deepEqual(forward, expected);
  const backward = [location(state)];
  for (let count = 1; count < expected.length; count++) {
    state = step(state, -1);
    backward.push(location(state));
  }
  assert.deepEqual(backward, expected.toReversed());
});

test("round selection and timeline seeking leave results without resetting perspective", () => {
  const final = { ...initial, roundIndex: 2, stepIndex: 3, reveal: false };
  const sought = playbackReducer(final, { type: "seek", index: 1 });
  assert.deepEqual(location(sought), [2, 1, "table"]);
  assert.equal(sought.animateDraw, false);
  assert.equal(sought.reveal, false);
  assert.equal(
    playbackReducer(sought, { type: "play", timelines }).playing,
    true,
  );
  const selected = playbackReducer(final, { type: "round", index: 1 });
  assert.deepEqual(selected, {
    roundIndex: 1,
    stepIndex: 0,
    seat: 2,
    reveal: false,
    playing: false,
    animateDraw: false,
  });
});

test("perspective changes preserve settlement position and do not replay draw animation", () => {
  const state = playbackReducer(
    { ...initial, stepIndex: 3, playing: true, animateDraw: true },
    { type: "seat", seat: 1 },
  );
  assert.equal(state.stepIndex, 3);
  assert.equal(state.seat, 1);
  assert.equal(state.playing, false);
  assert.equal(state.animateDraw, false);
});
