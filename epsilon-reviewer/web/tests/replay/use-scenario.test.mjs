import assert from "node:assert/strict";
import test from "node:test";
import { withTile } from "../../src/replay/scenario/edit.ts";
import { useScenario } from "../../src/replay/scenario/useScenario.ts";
import {
  ACTIONS,
  change,
  discardAction,
  game,
  round,
  table,
} from "./fixtures.mjs";
import { mountHook } from "./hooks.mjs";

const GAME = game([
  round(
    [
      change("tsumo", 0, { draw: "1s" }),
      change("dahai", 3, { river: [0, 0, { tile: "9m" }] }),
    ],
    {
      start: table({ 0: { hand: ["1m", "2m", "3m"] } }),
    },
  ),
]);
const DORA = { kind: "dora", index: 0 };
const DRAWN = { kind: "hand", seat: 0, index: 3 };

/** 席 0 が判断する位置での、usePlayback の値のうち useScenario が読む物。 */
const at = (index) => ({
  game: GAME,
  round: GAME.rounds[0],
  index,
  seat: 0,
  table: GAME.rounds[0].tables[index],
  decision: { seat: 0, eventIndex: 40 + index, set: { candidates: [] } },
  candidates: [],
  dispatch() {},
});

/** もしもを始めたフックと、サーバへの要求。要求は、queries の answer か refuse を呼ぶまで返らない。 */
async function open(t, playback = at(1)) {
  const queries = [];
  const evaluate = (query, signal) =>
    new Promise((resolve, reject) =>
      queries.push({ query, signal, answer: resolve, refuse: reject }),
    );
  const hook = await mountHook(
    (value) => useScenario(value, evaluate),
    playback,
  );
  t.after(hook.unmount);
  await hook.act(() => hook.current.toggle());
  const setDora = (tile) =>
    hook.act(() =>
      hook.current.editing.change(
        withTile(hook.current.editing.table, DORA, tile),
      ),
    );
  return { hook, queries, setDora };
}
const ANSWER = {
  candidates: [
    [discardAction("2m"), 0.7],
    [discardAction("1m"), 0.3],
  ],
  warnings: [{ kind: "rinshan", gained: true }],
};

test("the status follows the edits and their analysis", async (t) => {
  const { hook, queries, setDora } = await open(t);
  assert.equal(hook.current.status, "idle");
  await setDora("2p");
  assert.equal(hook.current.status, "ready");
  assert.deepEqual([...hook.current.changed], ["dora:0"]);
  assert.deepEqual(hook.current.table.dora, ["2p"]);

  await hook.act(() => hook.current.analyse());
  assert.equal(hook.current.status, "loading");
  assert.deepEqual(queries[0].query, {
    round: 0,
    eventIndex: 41,
    seat: 0,
    edits: { dora: [{ index: 0, tile: "2p" }] },
  });
  await hook.act(() => queries[0].answer(ANSWER));
  assert.equal(hook.current.status, "done");
  assert.deepEqual(
    hook.current.candidates.map(({ tiles }) => tiles[0]),
    ["2m", "1m"],
  );
  assert.deepEqual(hook.current.warnings, ANSWER.warnings);
  assert.notEqual(hook.current.comparison, null);

  await setDora("3p");
  assert.equal(hook.current.status, "stale");
  await setDora("2p");
  assert.equal(hook.current.status, "done");

  await hook.act(() => hook.current.revertAll());
  assert.equal(hook.current.status, "idle");
  assert.equal(hook.current.table, at(1).table);
});

test("a newer request and leaving the edits cancel the older request", async (t) => {
  const { hook, queries, setDora } = await open(t);
  await setDora("2p");
  await hook.act(() => hook.current.analyse());
  await hook.act(() => hook.current.analyse());
  assert.deepEqual(
    queries.map(({ signal }) => signal.aborted),
    [true, false],
  );
  await hook.act(() => hook.current.revertAll());
  assert.equal(queries[1].signal.aborted, true);
  await hook.act(() => queries[1].answer(ANSWER));
  assert.equal(hook.current.status, "idle");
});

test("a refused edit can be analysed again and says whether it added norths", async (t) => {
  const { hook, queries, setDora } = await open(t);
  await setDora("2p");
  await hook.act(() => hook.current.analyse());
  const refusal = new Error("refused");
  await hook.act(() => queries[0].refuse(refusal));
  assert.equal(hook.current.status, "error");
  assert.deepEqual(hook.current.failure, { error: refusal, addsKita: false });
  await setDora("3p");
  assert.deepEqual(
    [hook.current.status, hook.current.failure],
    ["ready", null],
  );
});

test("a call leads to the discard after it, and back to the edits", async (t) => {
  const { hook, queries, setDora } = await open(t, at(2));
  const call = { actionId: ACTIONS.pon(), type: "PON" };
  await hook.act(() => hook.current.branchTo(call));
  assert.equal(queries[0].query.call, call.actionId);
  assert.deepEqual(
    [hook.current.listStatus, hook.current.editing, hook.current.branch.done],
    ["loading", null, false],
  );
  const after = table({ 0: { hand: ["1m"] } });
  await hook.act(() => queries[0].answer({ ...ANSWER, table: after }));
  assert.equal(hook.current.table, after);
  assert.equal(hook.current.comparison, null);
  await hook.act(() => hook.current.branch.leave());
  assert.equal(hook.current.branch, null);
  assert.notEqual(hook.current.editing, null);

  await hook.act(() => hook.current.branchTo(call));
  await hook.act(() => hook.current.branch.leave());
  assert.equal(queries[1].signal.aborted, true);
  assert.equal(hook.current.branch, null);

  // 変えた局面の候補は、解析するまで分からない。
  await setDora("2p");
  assert.equal(hook.current.branchTo, null);
});

// 選んでいる所は、その判断の局面の中の位置を指す。別の判断の描画に残ると、編集の吹き出しがその局面に無い牌を読む。
test("the selection and the original table belong to one decision, and its edits are kept", async (t) => {
  const { hook, setDora } = await open(t);
  await hook.act(() => hook.current.editing.select(DRAWN));
  const drawn = hook.seen.length;
  await hook.render(at(2));
  assert.ok(
    hook.seen.slice(drawn).every(({ editing }) => editing.selection === null),
  );

  await hook.render(at(1));
  await setDora("2p");
  await hook.act(() => hook.current.toggleOriginal());
  assert.deepEqual(
    [hook.current.original, hook.current.editing, hook.current.table],
    [true, null, at(1).table],
  );
  await hook.render(at(2));
  assert.equal(hook.current.changed.size, 0);
  assert.notEqual(hook.current.editing, null);
  await hook.render(at(1));
  assert.deepEqual(
    [hook.current.original, hook.current.changed.size],
    [false, 1],
  );
});
