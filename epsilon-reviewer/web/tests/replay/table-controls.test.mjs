import test from "node:test";
import assert from "node:assert/strict";
import {
  BAR_WIDTHS,
  MINIMUM_UI_SCALE,
  SCENARIO_PANEL,
  SMALL_SCENARIO_PANEL,
} from "../../src/features/replay/screen/screenForm.ts";
import { readFileSync } from "node:fs";
import {
  chooseSpot,
  fitCandidates,
  NAME_TAGS,
  RIICHI_BESIDE,
  slideAlongEdge,
  TAG_EDGE,
  TAG_ROOM,
} from "../../src/features/replay/table/renderer/nameTags.ts";
import {
  DESKTOP_BAR,
  PORTRAIT_BAR,
  SCENARIO_BUTTONS,
  SCENARIO_PANEL_STYLE,
  SMALL_SCENARIO_PANEL_STYLE,
} from "./table-fixtures.mjs";

test("the control sizes cover the round and seat pickers, the step and play buttons and the settings on every layout", () => {
  assert.deepEqual(DESKTOP_BAR, {
    widths: { full: 614, compact: 482 },
    icon: 62,
    height: 62,
  });
  assert.deepEqual(PORTRAIT_BAR, {
    width: 176,
    height: 88,
    right: 10,
    top: 16,
  });
});

test("the Modern candidate column gives the third row to the actual choice only when the actual choice does not fit below the west name tag", () => {
  const { candidatesTop } = NAME_TAGS.modern;
  const site = { height: 375, bottom: 375, tagBottom: 160, scale: 0.64 },
    // 候補欄の決まった場所（上家の名札の下）と、欄の下の端の限り。
    preferred = Math.max(375 * 0.35, 160 + 12 * 0.64),
    floor = 375 - 8 * 0.64;
  const fit = (full, squeezed, yielding) =>
    fitCandidates(
      candidatesTop,
      site,
      (tight) => (tight ? squeezed : full),
      yielding,
    );
  // 実際の選択まで並べても収まれば、3 番目の候補を外さない。
  assert.deepEqual(fit(floor - preferred - 1, 150, true), {
    top: preferred,
    tight: false,
  });
  // 収まらなければ、3 番目の候補を外した欄を決まった場所に置く。
  assert.deepEqual(fit(floor - preferred + 1, 150, true), {
    top: preferred,
    tight: true,
  });
  // 外しても収まらなければ、外した欄を下の端に収まる所まで上げる。
  assert.deepEqual(fit(260, 230, true), { top: floor - 230, tight: true });
  // 場所を譲れる候補が無ければ、欄を下の端に収まる所まで上げる。
  assert.deepEqual(fit(260, 0, false), { top: floor - 260, tight: false });
  // 候補欄を卓に重ねない形には、決まりが無い。
  assert.equal(NAME_TAGS.sidebar.candidatesTop, null);
});

test("the Modern candidate column stays above the own name tag when the tag lies under the column", () => {
  const { candidatesTop } = NAME_TAGS.modern;
  // 自家の名札の上の「リーチ」の文字の上端が 300 にあれば、欄の下の端はそこから 8 × 縮尺だけ上に来る。
  const top = fitCandidates(
    candidatesTop,
    { height: 375, bottom: 300, tagBottom: 100, scale: 0.64 },
    () => 190,
    false,
  ).top;
  assert.ok(
    Math.abs(top + 190 - (300 - 8 * 0.64)) < 1e-9,
    `the column ends at ${top + 190}`,
  );
});

test("the opposite and own name tags write riichi beside the tag, so the room above the table and below the hand leaves out its height", () => {
  for (const [form, rules] of Object.entries(NAME_TAGS))
    for (const seat of ["south", "north", "west", "east"]) {
      const box = rules.size(seat, 1);
      assert.equal(box.beside, RIICHI_BESIDE.has(seat), `${form} ${seat}`);
      if (box.beside) assert.equal(box.riichi, 0, `${form} ${seat}`);
    }
  assert.deepEqual([...RIICHI_BESIDE].sort(), ["north", "south"]);
  // 横長の形の名札の高さは、列との間・名札・画面の端との間だけ。
  const { gap, size } = NAME_TAGS.sidebar;
  assert.equal(TAG_ROOM, gap + size("north", 1).height + TAG_EDGE);
  // 「リーチ」を名札の左に出す CSS の席は、RIICHI_BESIDE と同じ。
  const css = readFileSync(
    new URL("../../src/features/replay/styles/nameTags.css", import.meta.url),
    "utf8",
  );
  const rule = css.slice(
    css.indexOf(":is("),
    css.indexOf(".em-player-riichi {", css.indexOf(":is(")),
  );
  assert.deepEqual(
    [...rule.matchAll(/data-player-label="(\w+)"/g)].map((m) => m[1]).sort(),
    ["north", "south"],
  );
});

test("a name tag slides along the outer edge of its row only as far as the first clear place", () => {
  const place = (offset) => ({ x: offset, y: 0, w: 10, h: 10 });
  const slide = (clear, covered = () => 1) =>
    slideAlongEdge(
      place,
      (tag) => clear(tag.x),
      (tag) => covered(tag.x),
      2,
      10,
    ).x;
  // 決まった所が空いていれば動かさない。
  assert.equal(
    slide(() => true),
    0,
  );
  // 持ち主から見て右と左の、ずらしの小さいほう。同じなら右。
  assert.equal(
    slide((x) => x === -4 || x === 6),
    -4,
  );
  assert.equal(
    slide((x) => Math.abs(x) === 4),
    4,
  );
  // どこも空いていなければ、重なる面積がいちばん小さい所。
  assert.equal(
    slide(
      () => false,
      (x) => Math.abs(x - 6),
    ),
    6,
  );
});

test("a name tag takes the first clear spot, and otherwise the first spot with the least overlap", () => {
  const spots = ["beside", "inside", "above"];
  const pick = (clear, covered = {}) =>
    chooseSpot(
      spots,
      (spot) => clear.includes(spot),
      (spot) => covered[spot],
    );
  assert.equal(pick(["inside", "above"]), "inside");
  assert.equal(pick([], { beside: 30, inside: 10, above: 10 }), "inside");
});

test("the bar widths the screen form chooses between are the widths the stylesheet gives each form", () => {
  assert.deepEqual(DESKTOP_BAR.widths, BAR_WIDTHS);
});

test("the room the name tags leave for the what-if panel is the size the stylesheet gives the panel", () => {
  assert.equal(SCENARIO_PANEL_STYLE.minWidth, SCENARIO_PANEL.minWidth);
  assert.equal(SCENARIO_PANEL_STYLE.minimumScale, SCENARIO_PANEL.minimumScale);
  assert.ok(
    Math.abs(SCENARIO_PANEL_STYLE.height - SCENARIO_PANEL.height) < 1e-9,
    `the stylesheet makes the panel ${SCENARIO_PANEL_STYLE.height}px tall`,
  );
});

test("the small what-if panel is the size the name tags leave room for and the what-if buttons stay finger-sized in every place", () => {
  assert.deepEqual(SMALL_SCENARIO_PANEL_STYLE, SMALL_SCENARIO_PANEL);
  for (const [place, scale] of Object.entries(SCENARIO_BUTTONS.scales))
    for (const part of ["analyse", "icon"])
      assert.ok(
        scale * SCENARIO_BUTTONS[part] >= 32 - 1e-9,
        `${place}: ${part} is ${scale * SCENARIO_BUTTONS[part]}px`,
      );
});

test("the buttons of the bar stay finger-sized at the smallest scale", () => {
  for (const units of [DESKTOP_BAR.icon, DESKTOP_BAR.height])
    assert.ok(
      units * MINIMUM_UI_SCALE >= 32,
      `${units} units shrink to ${units * MINIMUM_UI_SCALE}px`,
    );
});
