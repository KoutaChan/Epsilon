import type errors from "../../../language/ja/errors.json";
import type mahjong from "../../../language/ja/mahjong.json";
import type replay from "../../../language/ja/replay.json";
import type shell from "../../../language/ja/shell.json";

// 画面の文言は language/<言語>/ の shell・replay・mahjong・errors にある（desktop.json はメインプロセスだけが読む）。
// キーの型は ja のファイルから作る。どの言語も同じキーを持つことは tools/check-language.mjs が確かめる。

export type MessageKey =
  | keyof typeof shell
  | keyof typeof replay
  | keyof typeof mahjong
  | keyof typeof errors;

/**
 * キーの文言を返し、文言の中の {名前} を渡した値で置き換える。値の無い {名前} はそのまま残す。文言の無いキー（牌譜の
 * 値から作ったキー）では、キーをそのまま返す。
 */
export type Translate = (
  key: MessageKey,
  values?: Readonly<Record<string, string | number>>,
) => string;

const PLACEHOLDER = /\{(\w+)\}/g;

const files = import.meta.glob<Record<string, string>>(
  "../../../language/*/{shell,replay,mahjong,errors}.json",
  { eager: true, import: "default" },
);
const catalogs = new Map<string, Record<string, string>>();
for (const [path, messages] of Object.entries(files)) {
  const id = path.split("/").at(-2)!;
  catalogs.set(id, { ...catalogs.get(id), ...messages });
}
const translators = new Map(
  [...catalogs].map(([id, messages]) => [id, translatorOf(messages)]),
);

/** 選べる言語（language/ のフォルダーの順）と、その言語での呼び名。 */
export const languages = [...catalogs].map(([id, messages]) => ({
  id,
  name: messages["language.name"]!,
}));

/** その言語の Translate。同じ言語にはいつも同じ関数を返す。 */
export function translator(language: string): Translate {
  const translate = translators.get(language);
  if (translate === undefined)
    throw new RangeError(`Unknown language: ${language}`);
  return translate;
}

function translatorOf(messages: Readonly<Record<string, string>>): Translate {
  return (key, values = {}) =>
    (messages[key] ?? key).replace(PLACEHOLDER, (token, name: string) =>
      Object.hasOwn(values, name) ? String(values[name]) : token,
    );
}
