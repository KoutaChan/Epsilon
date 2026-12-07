import type { RankReward, RewardUnit } from "@epsilon-reviewer/protocol/model";
import {
  lossInRewardUnit,
  rewardUnitKey,
  type RewardUnitKey,
} from "@epsilon-reviewer/protocol/result";

/** 報酬の単位ごとの、損失を出す小数の桁数。天鳳 pt は 0.01 pt まで出す。 */
const UNIT_DIGITS: Readonly<Record<RewardUnit, number>> = {
  TENHOU_PT: 2,
  RANK: 3,
};
/** 効用のままの損失（従来の値）を出す小数の桁数。 */
const UTILITY_DIGITS = 3;

/**
 * 損失の出し方。reward はモデルが学んだ報酬の単位（天鳳 pt など）に直し、raw はモデルの効用のまま（従来の値）に
 * する。
 */
export type LossUnit = "reward" | "raw";

export const LOSS_UNITS: readonly LossUnit[] = ["reward", "raw"];

/** 損失の出し方の既定。 */
const DEFAULT_LOSS_UNIT: LossUnit = "reward";

/** 端末に残した値から、損失の出し方を読む。残していないか、知らない値なら既定の出し方。 */
export function lossUnitOf(stored: string | null): LossUnit {
  return LOSS_UNITS.find((unit) => unit === stored) ?? DEFAULT_LOSS_UNIT;
}

/**
 * 損失（最善手との価値の差、その平均、悪手のしきい値）を文字にする関数を作る。符号は付けない。出し方が reward で、
 * モデルが報酬を学んでいれば、その単位の文字（例: 「0.68 pt」）にする。出し方が raw のときと、報酬の無いモデル
 * では、効用のまま単位を付けずに小数 3 桁にする。
 *
 * @param locale 数の書き方を決める言語
 * @param unitName 単位の名前を、言語のキーから引く
 * @param lossUnit 損失の出し方
 */
export function lossFormatter(
  reward: RankReward | undefined,
  locale: string,
  unitName: (key: RewardUnitKey) => string,
  lossUnit: LossUnit,
): (loss: number) => string {
  const applied = lossUnit === "reward" ? reward : undefined,
    digits = applied === undefined ? UTILITY_DIGITS : UNIT_DIGITS[applied.unit],
    unit = rewardUnitKey(applied),
    number = new Intl.NumberFormat(locale, {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  return (loss) => {
    const text = number.format(lossInRewardUnit(loss, applied));
    return unit === null ? text : `${text} ${unitName(unit)}`;
  };
}
