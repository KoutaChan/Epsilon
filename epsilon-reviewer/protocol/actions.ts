import { RED_FIVES, tileTypeCode } from "./tiles.ts";

/** 行動の種類ごとの、行動の番号の始まり。Java の Action.Type と同じ順に並べる。 */
const FIRST_ACTION_ID = {
  DAHAI: 0,
  CHI: 74,
  PON: 155,
  DAIMINKAN: 192,
  ANKAN: 226,
  KAKAN: 260,
  RIICHI_DAHAI: 294,
  TSUMO_AGARI: 368,
  RON_AGARI: 369,
  PASS: 370,
  KYUSHU_KYUHAI: 371,
  NUKI: 372,
} as const;

export type ActionType = keyof typeof FIRST_ACTION_ID;
export const ACTION_TYPES = Object.keys(FIRST_ACTION_ID) as ActionType[];

/** 使った牌を候補の行に書く行動の種類。ほかの種類の牌は、行動の番号で決まる。 */
export const CALL_TYPES: ReadonlySet<ActionType> = new Set<ActionType>([
  "CHI",
  "PON",
  "DAIMINKAN",
  "ANKAN",
  "KAKAN",
]);

/** 行動の番号だけで決まる、行動の中身。 */
export interface ActionShape {
  type: ActionType;
  tsumogiri: boolean;
  /** 切る牌。打牌とリーチの打牌だけが持ち、ほかは null。 */
  tile: string | null;
}

export function isActionId(value: unknown): value is number {
  return (
    typeof value === "number" &&
    Number.isInteger(value) &&
    value >= 0 &&
    value <= FIRST_ACTION_ID.NUKI
  );
}

/** @throws RangeError 行動の番号でない */
export function actionOf(actionId: number): ActionShape {
  if (!isActionId(actionId))
    throw new RangeError(`Invalid action ID: ${actionId}`);
  const type = ACTION_TYPES.findLast((it) => FIRST_ACTION_ID[it] <= actionId)!;
  if (type !== "DAHAI" && type !== "RIICHI_DAHAI")
    return { type, tsumogiri: false, tile: null };
  // 手出し 34・ツモ切り 34・赤の手出し 3・赤のツモ切り 3 の順に並ぶ。
  const index = actionId - FIRST_ACTION_ID[type];
  return index < 68
    ? { type, tsumogiri: index >= 34, tile: tileTypeCode(index % 34) }
    : { type, tsumogiri: index >= 71, tile: RED_FIVES[(index - 68) % 3]! };
}
