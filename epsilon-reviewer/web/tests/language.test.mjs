import { CLIENT_ERROR_CODES } from "@epsilon-reviewer/protocol/errors";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { runnerImport } from "vite";
import {
  actionKey,
  errorText,
  roundName,
  seatName,
  seatWind,
  yakuName,
} from "../src/language/format.ts";

// catalog.ts は import.meta.glob で言語のファイルを集めるので、Vite で読み込む。
const { module: catalog } = await runnerImport("/src/language/catalog.ts", {
  root: fileURLToPath(new URL("../", import.meta.url)),
  configFile: false,
  logLevel: "silent",
});
const ja = catalog.translator("ja");
const en = catalog.translator("en");
const zh = catalog.translator("zh");
const read = async (path) =>
  JSON.parse(
    await readFile(new URL(`../../language/${path}`, import.meta.url), "utf8"),
  );

test("the languages are the folders, and their messages are the screens' files", async () => {
  assert.deepEqual(catalog.languages, [
    { id: "en", name: "English" },
    { id: "ja", name: "日本語" },
    { id: "zh", name: "简体中文" },
  ]);
  assert.throws(() => catalog.translator("fr"), RangeError);
  for (const file of ["shell", "replay", "mahjong", "errors"])
    for (const [key, message] of Object.entries(await read(`ja/${file}.json`)))
      assert.equal(ja(key), message);
  assert.equal(zh("language.name"), "简体中文");
  for (const file of ["shell", "replay", "mahjong", "errors"])
    for (const [key, message] of Object.entries(await read(`zh/${file}.json`)))
      assert.equal(zh(key), message);
  const [desktop] = Object.keys(await read("ja/desktop.json"));
  assert.equal(ja(desktop), desktop);
});

test("a placeholder takes its value once and stays when it has none", () => {
  assert.equal(en("common.player", { number: 3 }), "Player 3");
  assert.equal(en("common.player", { other: 3 }), "Player {number}");
  assert.equal(en("common.player", { number: "{number}" }), "Player {number}");
  assert.equal(en("common.player"), "Player {number}");
});

test("a failure is told by its code, and an unknown one as a failed operation", () => {
  for (const code of CLIENT_ERROR_CODES)
    assert.equal(errorText({ code }, en), en(`errors.${code}`));
  for (const error of [new Error("x"), { code: "teapot" }, "x", null])
    assert.equal(errorText(error, en), en("errors.operation_failed"));
  assert.equal(
    errorText({ code: "invalid_result", message: "$.rounds" }, en),
    `${en("errors.invalid_result")} $.rounds`,
  );
});

test("winds count from the dealer, with three or four players", () => {
  assert.equal(seatName(1, { dealer: 2, seats: 4 }, ja), "北家");
  assert.equal(seatName(1, { dealer: 2, seats: 3 }, ja), "西家");
  assert.equal(seatWind(2, { dealer: 2, seats: 3 }, ja, true), "東");
  assert.equal(roundName({ roundIndex: 5, seats: 4 }, ja), "南2局");
  assert.equal(roundName({ roundIndex: 5, seats: 3 }, ja), "南3局");
  assert.equal(roundName({ roundIndex: 6, seats: 3 }, ja), "西1局");
});

test("actions and yaku have their own names", () => {
  assert.equal(en(actionKey("RIICHI_DAHAI", false)), "Riichi");
  assert.equal(en(actionKey("RIICHI_DAHAI", true)), "Riichi (tsumogiri)");
  assert.equal(en(actionKey("PON", false)), "Pon");
  assert.equal(yakuName("RIICHI", ja), ja("yaku.RIICHI"));
  for (const code of ["TENHOU_999", "constructor", "__proto__"])
    assert.equal(yakuName(code, ja), ja("outcome.unknownYaku"));
});
