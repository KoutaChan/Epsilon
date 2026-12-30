import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import type desktop from "../../language/ja/desktop.json";
import type shell from "../../language/ja/shell.json";

/** メインプロセスで使う文言。ウィンドウの題名と、ネイティブのダイアログの文言が入る。 */
export type Messages = Readonly<
  Record<keyof typeof shell | keyof typeof desktop, string>
>;

/** 言語の id（language/<id>/ のフォルダー名）と、その言語の文言。どの言語にも全てのキーがある。 */
export type Languages = ReadonlyMap<string, Messages>;

/** @throws Error フォルダーかファイルを読めないとき */
export function loadLanguages(directory: string): Languages {
  const read = (id: string, file: string) =>
    JSON.parse(readFileSync(path.join(directory, id, file), "utf8")) as object;
  return new Map(
    readdirSync(directory, { withFileTypes: true })
      .filter((entry) => entry.isDirectory())
      .map(({ name: id }) => [
        id,
        { ...read(id, "shell.json"), ...read(id, "desktop.json") } as Messages,
      ]),
  );
}

/** OS の言語（en-US など）に合う言語の id。その言語が無ければ ja。 */
export function matchLanguage(locale: string, languages: Languages): string {
  const [base = ""] = locale.split("-");
  return [locale, base].find((id) => languages.has(id)) ?? "ja";
}
