import type { ActionType } from "@epsilon-reviewer/protocol/actions";
import type { MessageKey } from "./catalog.ts";

// 行動の種類と表示する文言の対応を、型で検査できる一覧で定義する。
export const actionMessageKeys = {
  DAHAI: "action.dahai",
  CHI: "action.chi",
  PON: "action.pon",
  DAIMINKAN: "action.daiminkan",
  ANKAN: "action.ankan",
  KAKAN: "action.kakan",
  RIICHI_DAHAI: "action.riichi",
  TSUMO_AGARI: "action.tsumo",
  RON_AGARI: "action.ron",
  PASS: "action.pass",
  KYUSHU_KYUHAI: "action.kyushu",
  NUKI: "action.nuki",
} as const satisfies Record<ActionType, MessageKey>;

export function actionMessage(
  type: ActionType,
  tsumogiri: boolean,
): MessageKey {
  if (tsumogiri && type === "DAHAI") return "action.dahaiTsumogiri";
  if (tsumogiri && type === "RIICHI_DAHAI") return "action.riichiTsumogiri";
  return actionMessageKeys[type];
}
