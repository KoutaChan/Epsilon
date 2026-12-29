import { actionOf, type ActionType } from "@epsilon-reviewer/protocol/actions";
import type { CandidateSet } from "@epsilon-reviewer/protocol/result";

/** 画面に出す候補。 */
export interface Candidate {
  readonly actionId: number;
  readonly type: ActionType;
  readonly tsumogiri: boolean;
  /** 切る牌か、鳴きに使う牌。牌の無い手では空。 */
  readonly tiles: readonly string[];
  readonly probability: number;
  /** 最善手との価値の差。価値を推定しないモデルでは null。 */
  readonly loss: number | null;
  /** 牌譜で選んだ手か。 */
  readonly chosen: boolean;
}

/** @param temperature 価値を推定するモデルの、表示する確率を作る温度。無ければ、候補の値は確率 */
export function readCandidates(
  { candidates, chosen }: CandidateSet,
  temperature: number | undefined,
): readonly Candidate[] {
  const values = candidates.map((row) => row[1]);
  const probabilities =
    temperature === undefined ? values : softmax(values, temperature);
  return candidates.map((row, index) => {
    const { type, tsumogiri, tile } = actionOf(row[0]);
    return {
      actionId: row[0],
      type,
      tsumogiri,
      tiles: row.length === 3 ? row[2] : tile === null ? [] : [tile],
      probability: probabilities[index]!,
      loss: temperature === undefined ? null : row[1],
      chosen: index === chosen,
    };
  });
}

/** 損失から確率を作る。Java の表示と同じ値になるように、候補の順に足し、float32 に丸める。 */
function softmax(losses: readonly number[], temperature: number): number[] {
  const weights = losses.map((loss) => Math.exp(-loss / temperature));
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  return weights.map((weight) => Math.fround(weight / total));
}

/** 上位だけを出す欄に並べる件数。 */
const TOP = 3;

/** 上位だけを出す欄の行。 */
export interface TopCandidates {
  readonly top: readonly Candidate[];
  /** 上位に入らなかった、実際の選択。本来の順位のまま、区切って末尾に出す。 */
  readonly outside: Candidate | null;
  /** 欄が画面に収まらないときに外す、最後の候補。実際の選択なら外さないので null。 */
  readonly yielding: Candidate | null;
}

/**
 * @param comparing もしもの候補を元の局面と比べているか。実際の選択は元の局面での手なので、比べている間は末尾に出さない
 */
export function topCandidates(
  candidates: readonly Candidate[],
  comparing: boolean,
): TopCandidates {
  const top = candidates.slice(0, TOP);
  const last = top[TOP - 1];
  return {
    top,
    outside:
      (!comparing && candidates.slice(TOP).find(({ chosen }) => chosen)) ||
      null,
    yielding: last && !last.chosen ? last : null,
  };
}
