import type { RankReward, RewardUnit } from "@epsilon-reviewer/protocol/model";
import type { MessageKey, Translate } from "../../language/catalog.ts";

/** 報酬の単位ごとの、損失の小数の桁数、数に添える単位、設定で選ぶときの名前。 */
export const REWARD_FORMATS = {
  TENHOU_PT: {
    digits: 2,
    unit: "replay.unitTenhouPt",
    name: "replay.lossUnitTenhouPt",
  },
  RANK: { digits: 3, unit: "replay.unitRank", name: "replay.lossUnitRank" },
  POINTS: {
    digits: 2,
    unit: "replay.unitPoints",
    name: "replay.lossUnitPoints",
  },
} as const satisfies Record<
  RewardUnit,
  { digits: number; unit: MessageKey; name: MessageKey }
>;

/** モデルの効用のままの損失の、小数の桁数。 */
const UTILITY_DIGITS = 3;

/**
 * 損失（最善手との価値の差）を文字にする関数を作る。符号は付けない。
 *
 * @param reward 損失を直す報酬の単位。無ければ、モデルの効用のまま、単位を付けずに出す
 */
export function lossFormat(
  reward: RankReward | undefined,
  language: string,
  t: Translate,
): (loss: number) => string {
  const { digits, unit } = reward
    ? REWARD_FORMATS[reward.unit]
    : { digits: UTILITY_DIGITS, unit: null };
  const number = new Intl.NumberFormat(language, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
  return (loss) => {
    const text = number.format(loss * (reward?.scale ?? 1));
    return unit ? `${text} ${t(unit)}` : text;
  };
}
