import { actionOf } from "@epsilon-reviewer/protocol/actions";
import type { CandidateSet } from "@epsilon-reviewer/protocol/result";
import type { Game } from "./types.ts";

/** 最善手との価値の差（モデルの効用）がこれ未満なら、最善とほぼ同じとみなす。 */
const NEAR_LOSS = 0.002;
/** 最善手との価値の差（モデルの効用）がこれ以上なら、悪手とみなす。 */
export const MISTAKE_LOSS = 0.005;
/** 確率だけを出すモデルで、最善でない手の選択率がこれ未満なら、悪手とみなす。 */
const BAD_PROBABILITY = 0.05;

export type Grade = "best" | "near" | "inaccuracy" | "mistake";

/** 最善手との価値の差から、手の良し悪しを決める。 */
export function gradeLoss(loss: number): Grade {
  if (loss <= 0) return "best";
  if (loss < NEAR_LOSS) return "near";
  return loss < MISTAKE_LOSS ? "inaccuracy" : "mistake";
}

/** 実際の選択を AI の候補と比べた結果。 */
interface Verdict {
  /** AI の最善と一致したか。 */
  readonly matched: boolean;
  readonly badMove: boolean;
  /** 実際の選択の損失。価値を推定しないモデルでは null。 */
  readonly loss: number | null;
}

export interface Judgement extends Verdict {
  /** 判断の位置（Game.positions の番号）。 */
  readonly position: number;
  readonly round: number;
  readonly seat: number;
}

/** 対局の全ての判断を、位置の順に評価する。評価できない判断は含めない。 */
export function judgeDecisions(game: Game): readonly Judgement[] {
  const valued = game.temperature !== undefined;
  return game.positions.flatMap(({ round, decisions }, position) =>
    decisions.flatMap(({ seat, set }) => {
      const verdict = judge(set, valued);
      return verdict ? [{ position, round, seat, ...verdict }] : [];
    }),
  );
}

/**
 * 同じ牌の手出しとツモ切りは 1 つの手にまとめ、損失なら小さい方、確率なら合計で比べる。実際の選択が候補に無いときと、
 * まとめた手が 1 つしか無いときは評価しない。
 */
function judge(set: CandidateSet, valued: boolean): Verdict | null {
  const values = new Map<string | number, number>();
  let chosen: string | number | undefined;
  set.candidates.forEach(([actionId, value], index) => {
    const { type, tile } = actionOf(actionId);
    const move = tile === null ? actionId : `${type}:${tile}`;
    const other = values.get(move);
    values.set(
      move,
      other === undefined
        ? value
        : valued
          ? Math.min(other, value)
          : other + value,
    );
    if (index === set.chosen) chosen = move;
  });
  if (chosen === undefined || values.size < 2) return null;
  const value = values.get(chosen)!;
  if (valued) {
    const grade = gradeLoss(value);
    return {
      matched: grade === "best",
      badMove: grade === "mistake",
      loss: value,
    };
  }
  const matched = !isLower(value, Math.max(...values.values()));
  return {
    matched,
    badMove: !matched && isLower(value, BAD_PROBABILITY),
    loss: null,
  };
}

/** 確率を足したときの丸めの誤差ほどの差は、同じとみなす。 */
function isLower(value: number, reference: number): boolean {
  return reference - value > Number.EPSILON * Math.max(value, reference);
}

export interface JudgementSummary {
  /** 評価した判断の数。 */
  readonly reviewed: number;
  readonly matched: number;
  readonly badMoves: number;
  /** 平均の損失。損失のある判断が無ければ null。 */
  readonly meanLoss: number | null;
}

export function summarize(judgements: readonly Judgement[]): JudgementSummary {
  const losses = judgements.flatMap(({ loss }) => loss ?? []);
  return {
    reviewed: judgements.length,
    matched: judgements.filter(({ matched }) => matched).length,
    badMoves: judgements.filter(({ badMove }) => badMove).length,
    meanLoss:
      losses.length === 0
        ? null
        : losses.reduce((sum, loss) => sum + loss, 0) / losses.length,
  };
}
