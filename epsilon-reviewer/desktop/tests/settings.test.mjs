import assert from "node:assert/strict";
import { mkdtemp, readdir, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { loadLanguages, matchLanguage } from "../src/language.ts";
import { SettingsStore } from "../src/settings.ts";

const LANGUAGES = loadLanguages(
  fileURLToPath(new URL("../../language/", import.meta.url)),
);
const DEFAULTS = { resultsDirectory: path.resolve("結果"), language: "ja" };

async function fixture(t) {
  const directory = await mkdtemp(path.join(os.tmpdir(), "reviewer-settings-"));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const file = path.join(directory, "settings.json");
  return {
    directory,
    file,
    open: () => new SettingsStore(file, DEFAULTS, (id) => LANGUAGES.has(id)),
  };
}

test("a change is saved for the next start, and nothing is written before it", async (t) => {
  const { directory, open } = await fixture(t);
  const settings = open();
  assert.deepEqual(settings.value, DEFAULTS);
  assert.deepEqual(await readdir(directory), []);
  settings.update({ language: "en" });
  settings.update({ resultsDirectory: directory });
  const saved = { resultsDirectory: directory, language: "en" };
  assert.deepEqual(settings.value, saved);
  assert.deepEqual(open().value, saved);
  assert.deepEqual(await readdir(directory), ["settings.json"]);
});

test("a field that cannot be used falls back to its default", async (t) => {
  const { directory, file, open } = await fixture(t);
  for (const [saved, value] of [
    ["{", DEFAULTS],
    ["[]", DEFAULTS],
    [{ resultsDirectory: "relative", language: "en" }, { language: "en" }],
    [
      { resultsDirectory: directory, language: "../ja" },
      { resultsDirectory: directory },
    ],
  ]) {
    const text = typeof saved === "string" ? saved : JSON.stringify(saved);
    await writeFile(file, text);
    assert.deepEqual(open().value, { ...DEFAULTS, ...value }, text);
  }
});

test("a change that cannot be saved is not made", async (t) => {
  const { directory } = await fixture(t);
  const blocked = path.join(directory, "blocked");
  await writeFile(blocked, "a file where the folder should be");
  const file = path.join(blocked, "settings.json");
  const settings = new SettingsStore(file, DEFAULTS, () => true);
  assert.throws(() => settings.update({ language: "en" }));
  assert.deepEqual(settings.value, DEFAULTS);
});

test("the system locale picks the closest language that is shipped", () => {
  for (const [locale, language] of [
    ["en-US", "en"],
    ["en", "en"],
    ["ja-JP", "ja"],
    ["zh-CN", "zh"],
    ["zh", "zh"],
    ["fr-FR", "ja"],
    ["", "ja"],
  ])
    assert.equal(matchLanguage(locale, LANGUAGES), language, locale);
  assert.equal(LANGUAGES.get("en")["app.title"], "Epsilon AI Reviewer");
  assert.ok(LANGUAGES.get("en")["desktop.exportTitle"]);
  assert.equal(LANGUAGES.get("zh")["app.title"], "Epsilon AI 复盘器");
  assert.ok(LANGUAGES.get("zh")["desktop.exportTitle"]);
});
