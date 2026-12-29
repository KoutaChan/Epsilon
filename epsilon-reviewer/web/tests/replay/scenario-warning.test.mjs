import test from "node:test";
import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { createServer } from "vite";

const listeners = { addEventListener() {}, removeEventListener() {} };
const store = new Map();
globalThis.localStorage = {
  getItem: (key) => (store.has(key) ? store.get(key) : null),
  setItem: (key, value) => store.set(key, String(value)),
  removeItem: (key) => store.delete(key),
  clear: () => store.clear(),
};
globalThis.window = globalThis;
globalThis.HTMLIFrameElement = class {};
globalThis.document = {
  ...listeners,
  nodeType: 9,
  documentElement: { lang: "ja" },
  title: "",
};
globalThis.IS_REACT_ACT_ENVIRONMENT = true;

const React = await import("react");
const { act, createElement } = React;
const { renderToStaticMarkup } = await import("react-dom/server");
const { createRoot } = await import("react-dom/client");

const web = fileURLToPath(new URL("../../", import.meta.url));
const server = await createServer({
  root: web,
  configFile: false,
  logLevel: "silent",
  server: { middlewareMode: true },
  appType: "custom",
});
test.after(() => server.close());
const load = (path) => server.ssrLoadModule(path);

const { LanguageProvider } = await load("/src/language/LanguageProvider.tsx");
const { translator } = await load("/src/language/catalog.ts");
const { ScenarioControls } = await load(
  "/src/features/replay/ScenarioPanel.tsx",
);
const { CandidateList } = await load("/src/features/replay/CandidateList.tsx");
const { useScenario } = await load(
  "/src/features/replay/scenario/useScenario.ts",
);
const { NO_EDITS, applyEdits, listChanges, setNuki, setRiver } = await load(
  "/src/features/replay/scenario/scenario.ts",
);

function renderInLang(lang, element) {
  localStorage.setItem("epsilon-reviewer.language", lang);
  return renderToStaticMarkup(createElement(LanguageProvider, null, element));
}

function makeSanmaSnapshot() {
  return {
    index: 10,
    decision: true,
    eventIndex: 12,
    causeEventIndex: 6,
    actor: 0,
    frame: 3,
    set: { candidates: [[370, 1]] },
    players: [
      {
        seat: 0,
        name: "A",
        score: 35000,
        riichi: false,
        hand: ["1p", "2p"],
        draw: "3p",
        river: [{ tile: "9s" }],
        melds: [],
        nuki: 1,
      },
      {
        seat: 1,
        name: "B",
        score: 35000,
        riichi: false,
        hand: [],
        draw: null,
        river: [{ tile: "E" }],
        melds: [],
        nuki: 0,
      },
      {
        seat: 2,
        name: "C",
        score: 35000,
        riichi: false,
        hand: [],
        draw: null,
        river: [{ tile: "S" }],
        melds: [],
        nuki: 0,
      },
    ],
    dora: ["1s"],
    honba: 0,
    kyotaku: 0,
    remaining: 20,
    activeSeat: 0,
  };
}

const ROUND = {
  seats: 3,
  dealer: 0,
  wind: 0,
  number: 0,
  honba: 0,
  steps: [{ decision: false, eventIndex: 1, eventType: "tsumo", actor: 0 }],
};
const DECISION = {
  decision: true,
  actor: 0,
  eventIndex: 12,
  causeEventIndex: 6,
};

function makeScenarioProp(original, edits, overrides = {}) {
  const edited = applyEdits(original, edits, 0);
  return {
    available: true,
    active: true,
    canStart: true,
    toggle() {},
    decision: DECISION,
    board: "edited",
    showBoard() {},
    editing: true,
    selection: null,
    select() {},
    original,
    edited,
    display: edited.snapshot,
    changes: listChanges(edits, original, 0),
    status: "error",
    error: null,
    analyse() {},
    branch: null,
    branchTo: null,
    leaveBranch() {},
    listStatus: "error",
    candidates: [],
    comparison: null,
    warnings: [],
    setRiver() {},
    setDora() {},
    setHand() {},
    setScore() {},
    setSticks() {},
    setNuki() {},
    revert() {},
    canRevert: () => true,
    revertAll() {},
    ...overrides,
  };
}

function makePlayback(original) {
  return {
    model: { temperature: 1 },
    roundIndex: 0,
    round: ROUND,
    roundStart: { kyotaku: 0, honba: 0 },
    seat: 0,
    decision: DECISION,
    snapshot: original,
    candidates: [],
    dispatch() {},
  };
}

test("CandidateList uses generalized warningsTitle in en and ja and renders all furiten subtypes", () => {
  const snapshot = makeSanmaSnapshot();
  const pass = {
    actionId: 370,
    type: "PASS",
    tiles: [],
    probability: 1,
    valueLoss: 0,
    chosen: false,
    tsumogiri: false,
  };
  for (const [lang, expectedTitle] of [
    ["en", "Changes from the original position"],
    ["ja", "元の局面からの変化"],
  ]) {
    const t = translator(lang);
    const html = renderInLang(
      lang,
      createElement(CandidateList, {
        candidates: [pass],
        comparison: [pass],
        warnings: [
          { code: "furiten_gained", furiten: "DISCARD" },
          { code: "furiten_gained", furiten: "TEMPORARY" },
          { code: "furiten_gained", furiten: "RIICHI" },
          { code: "furiten_gained", furiten: "UNKNOWN" },
          { code: "furiten_lost" },
        ],
        round: ROUND,
        snapshot,
      }),
    );
    assert.ok(html.includes(`aria-label="${expectedTitle}"`), `${lang}: ${html}`);
    assert.ok(html.includes(`<header>${expectedTitle}`), `${lang}: ${html}`);
    for (const key of [
      "furiten_discard",
      "furiten_temporary",
      "furiten_riichi",
      "furiten_gained",
      "furiten_lost",
    ]) {
      assert.ok(
        html.includes(t(`scenario.warningShort.${key}`)),
        `${lang}: missing ${key} summary in ${html}`,
      );
      assert.ok(
        html.includes(t(`scenario.warning.${key}`)),
        `${lang}: missing ${key} detail in ${html}`,
      );
    }
    assert.ok(!html.includes("Side effects from kita edits"));
    assert.ok(!html.includes("北抜きの変更による副作用"));
  }
});

test("ScenarioControls uses scenario.kitaEditFailed only for invalid_edit when adding kita", () => {
  const original = makeSanmaSnapshot();
  const playback = makePlayback(original);
  const elements = { panel: { current: null } };

  const addKita = setNuki(NO_EDITS, original, 1, 1); // 0 -> 1
  const removeKita = setNuki(NO_EDITS, original, 0, 0); // 1 -> 0
  const riverOnly = setRiver(NO_EDITS, original, 1, 0, {
    tile: "W",
    tsumogiri: false,
  });

  // 1. invalid_edit + adding kita -> kitaEditFailed (en & ja)
  for (const lang of ["en", "ja"]) {
    const t = translator(lang);
    const html = renderInLang(
      lang,
      createElement(ScenarioControls, {
        elements,
        playback,
        scenario: makeScenarioProp(original, addKita, {
          error: { code: "invalid_edit" },
        }),
      }),
    );
    assert.ok(html.includes('role="alert"'));
    assert.ok(
      html.includes(t("scenario.kitaEditFailed")),
      `${lang}: expected kitaEditFailed in ${html}`,
    );
  }

  // 2. invalid_edit + removing kita only -> generic errors.invalid_edit
  const removeHtml = renderInLang(
    "en",
    createElement(ScenarioControls, {
      elements,
      playback,
      scenario: makeScenarioProp(original, removeKita, {
        error: { code: "invalid_edit" },
      }),
    }),
  );
  assert.ok(removeHtml.includes(translator("en")("errors.invalid_edit")));
  assert.ok(!removeHtml.includes(translator("en")("scenario.kitaEditFailed")));

  // 3. invalid_edit + river edit only -> generic errors.invalid_edit
  const riverHtml = renderInLang(
    "en",
    createElement(ScenarioControls, {
      elements,
      playback,
      scenario: makeScenarioProp(original, riverOnly, {
        error: { code: "invalid_edit" },
      }),
    }),
  );
  assert.ok(riverHtml.includes(translator("en")("errors.invalid_edit")));
  assert.ok(!riverHtml.includes(translator("en")("scenario.kitaEditFailed")));

  // 4. non-invalid_edit error (connection_failed) + adding kita -> connection_failed
  const netHtml = renderInLang(
    "en",
    createElement(ScenarioControls, {
      elements,
      playback,
      scenario: makeScenarioProp(original, addKita, {
        error: { code: "connection_failed" },
      }),
    }),
  );
  assert.ok(netHtml.includes(translator("en")("errors.connection_failed")));
  assert.ok(!netHtml.includes(translator("en")("scenario.kitaEditFailed")));
});

test("ScenarioControls suppresses kitaEditFailed when invalid_edit comes from a callError after kita analysis succeeded", async (t) => {
  const original = makeSanmaSnapshot();
  const playback = makePlayback(original);
  const elements = { panel: { current: null } };
  let step = 0;
  const client = {
    evaluate: async () => {
      step += 1;
      if (step === 1) return { candidates: [], warnings: [] };
      throw { code: "invalid_edit" };
    },
  };
  const seen = [];
  const Child = ({ value }) => {
    seen.push(value);
    return null;
  };
  const root = createRoot({
    ...listeners,
    nodeType: 1,
    tagName: "DIV",
    ownerDocument: document,
  });
  t.after(async () => { await act(async () => root.unmount()); });
  await act(async () =>
    root.render(
      createElement(({ pb }) => createElement(Child, { value: useScenario(pb, client) }), {
        pb: playback,
      }),
    ),
  );
  await act(async () => seen.at(-1).toggle());
  await act(async () => seen.at(-1).setNuki(1, 1));
  await act(async () => seen.at(-1).analyse());
  assert.equal(seen.at(-1).status, "done");

  // Now branchTo fails with callError = invalid_edit (e.g., riichi deposit overflow on call).
  await act(async () =>
    seen.at(-1).branchTo({
      actionId: 100,
      type: "PON",
      tiles: ["1p", "1p"],
      probability: 0.5,
      valueLoss: 0,
      chosen: false,
      tsumogiri: false,
    }),
  );
  assert.deepEqual(seen.at(-1).error, { code: "invalid_edit" });
  for (const lang of ["en", "ja"]) {
    const html = renderInLang(
      lang,
      createElement(ScenarioControls, { elements, playback, scenario: seen.at(-1) }),
    );
    assert.ok(html.includes(translator(lang)("errors.invalid_edit")));
    assert.ok(!html.includes(translator(lang)("scenario.kitaEditFailed")));
  }
});
