import type { ActionType } from "@epsilon-reviewer/protocol/actions";
import { isErrorCode } from "@epsilon-reviewer/protocol/errors";
import type { ModelInfo } from "@epsilon-reviewer/protocol/model";
import { isFields } from "@epsilon-reviewer/protocol/values";
import type { MessageKey, Translate } from "./catalog.ts";

const WINDS = ["east", "south", "west", "north"] as const;

/** 失敗を知らせる文。知らない失敗は operation_failed とし、開けない解析結果では合わない所の説明（英語）を添える。 */
export function errorText(error: unknown, t: Translate): string {
  const { code, message } = isFields(error) ? error : {};
  const text = t(`errors.${isErrorCode(code) ? code : "operation_failed"}`);
  return code === "invalid_result" ? `${text} ${message}` : text;
}

export function modelLabel({ displayName, version }: ModelInfo): string {
  return `${displayName} ${version}`.trim();
}

/** 対局者の名前。名前の無い席は「プレイヤー n」と呼ぶ。 */
export function playerName(name: string, seat: number, t: Translate): string {
  return name || t("common.player", { number: seat + 1 });
}

/** 席の自風を決める、局の親と人数。 */
interface Seating {
  readonly dealer: number;
  readonly seats: number;
}

/** 席の自風（東〜北）。short なら 1 文字。 */
export function seatWind(
  seat: number,
  { dealer, seats }: Seating,
  t: Translate,
  short = false,
): string {
  return windName((seat - dealer + seats) % seats, t, short);
}

/** 席の呼び名（東家〜北家）。 */
export function seatName(seat: number, seating: Seating, t: Translate): string {
  return t("mahjong.seat", { wind: seatWind(seat, seating, t) });
}

/** 局の呼び名。roundIndex は、場風の順番 × 人数 +（局 − 1）。 */
export function roundName(
  {
    roundIndex,
    seats,
  }: { readonly roundIndex: number; readonly seats: number },
  t: Translate,
  short = false,
): string {
  return t(short ? "mahjong.roundShort" : "mahjong.round", {
    wind: windName(Math.floor(roundIndex / seats), t, short),
    number: (roundIndex % seats) + 1,
  });
}

/** 行動の呼び名のキー。打牌とリーチは、ツモ切りを手出しと呼び分ける。 */
export function actionKey(type: ActionType, tsumogiri: boolean): MessageKey {
  return tsumogiri && (type === "DAHAI" || type === "RIICHI_DAHAI")
    ? `action.tsumogiri.${type}`
    : `action.${type}`;
}

/** 牌譜に書かれた役のコードの呼び名。文言の無いコードは「未対応の役」と呼ぶ。 */
export function yakuName(code: string, t: Translate): string {
  const key = `yaku.${code}`;
  const name = t(key as MessageKey);
  return name === key ? t("outcome.unknownYaku") : name;
}

function windName(wind: number, t: Translate, short: boolean): string {
  const name = WINDS[wind]!;
  return t(short ? `mahjong.${name}Short` : `mahjong.${name}`);
}
