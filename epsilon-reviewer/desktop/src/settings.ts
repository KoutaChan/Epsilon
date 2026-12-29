import type { DesktopSettings } from "@epsilon-reviewer/protocol/bridge";
import { isFields } from "@epsilon-reviewer/protocol/values";
import {
  closeSync,
  fsyncSync,
  mkdirSync,
  openSync,
  readFileSync,
  renameSync,
  writeSync,
} from "node:fs";
import path from "node:path";

/** デスクトップ版の設定。<userData>/settings.json に、変えたときだけ書く。 */
export class SettingsStore {
  readonly #file: string;
  #value: DesktopSettings;

  /**
   * @param defaults ファイルに無い項目と、使えない項目の値
   * @param isLanguage 言語の id が language/ の下のフォルダーにあるかを返す関数
   */
  constructor(
    file: string,
    defaults: DesktopSettings,
    isLanguage: (language: string) => boolean,
  ) {
    this.#file = file;
    const { resultsDirectory, language } = readFields(file);
    this.#value = {
      resultsDirectory:
        typeof resultsDirectory === "string" &&
        path.isAbsolute(resultsDirectory)
          ? resultsDirectory
          : defaults.resultsDirectory,
      language:
        typeof language === "string" && isLanguage(language)
          ? language
          : defaults.language,
    };
  }

  get value(): DesktopSettings {
    return this.#value;
  }

  /** 項目を変えて保存する。保存できなければ、値は変えずに例外を投げる。 */
  update(change: Partial<DesktopSettings>): void {
    const next = { ...this.#value, ...change };
    replaceFile(this.#file, JSON.stringify(next) + "\n");
    this.#value = next;
  }
}

/** ファイルの JSON のオブジェクト。ファイルが無いか、読めなければ空。 */
function readFields(file: string): Record<string, unknown> {
  try {
    const value: unknown = JSON.parse(readFileSync(file, "utf8"));
    return isFields(value) ? value : {};
  } catch {
    return {};
  }
}

/** 一時ファイルに書き終えてから置き換える。途中で止まっても、前の中身か新しい中身のどちらかが残る。 */
function replaceFile(file: string, text: string): void {
  mkdirSync(path.dirname(file), { recursive: true });
  const temporary = `${file}.tmp`;
  const handle = openSync(temporary, "w");
  try {
    writeSync(handle, text);
    fsyncSync(handle);
  } finally {
    closeSync(handle);
  }
  renameSync(temporary, file);
}
