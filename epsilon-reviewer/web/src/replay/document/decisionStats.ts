import { actionOf } from "@epsilon-reviewer/protocol/actions";
import {
  candidateProbabilities,
  type CandidateRow,
  type CandidateSet,
} from "@epsilon-reviewer/protocol/result";
import { gradeLoss, gradeProbability } from "./decisionGrade.ts";
import type { ReplayModel } from "./types.ts";

export interface PlayerDecisionSummary {
  readonly reviewed: number;
  readonly matched: number;
  readonly badMoves: number;
  /** 価値を推定した判断の平均損失。そうした判断が無ければ null。 */
  readonly meanLoss: number | null;
}

// 同じ牌の手出しとツモ切りは、1 つの打牌として扱う。赤牌は別の手のままにする。
function choiceKey(row: CandidateRow): string | number {
  const { type, tile } = actionOf(row[0]);
  return type === "DAHAI" || type === "RIICHI_DAHAI"
    ? `${type}:${tile}`
    : row[0];
}

/** 1 つの判断を AI の候補と比べた結果。 */
export interface DecisionJudgement {
  /** AI の最善と一致したか。 */
  readonly matched: boolean;
  /** 悪手か。 */
  readonly badMove: boolean;
  /** 価値を推定したモデルでの、実際の選択の損失。確率のモデルでは null。 */
  readonly loss: number | null;
}

/**
 * 判断を AI の候補と比べる。同じ牌の手出しとツモ切りは 1 つの打牌にまとめ、価値なら良い方（小さい方）の損失、
 * 確率なら 2 つの合計で比べる。実際の選択が候補に無いときと、まとめた候補が 1 つしか無いときは評価せず null を返す。
 *
 * @param valued モデルが価値を推定するか
 */
export function judgeDecision(
  set: CandidateSet,
  valued: boolean,
): DecisionJudgement | null {
  const probabilities = valued ? null : candidateProbabilities(set, undefined);
  const scores = new Map<string | number, number>();
  let chosenKey: string | number | undefined;
  set.candidates.forEach((row, index) => {
    const key = choiceKey(row);
    const previous = scores.get(key);
    const value = probabilities === null ? row[1] : probabilities[index]!;
    scores.set(
      key,
      valued ? Math.min(previous ?? Infinity, value) : (previous ?? 0) + value,
    );
    // まとめた手のどちらかを実際に選んでいれば、まとめた打牌を選んだとみなす。
    if (index === set.chosen) chosenKey = key;
  });
  if (chosenKey === undefined || scores.size < 2) return null;
  const chosen = scores.get(chosenKey)!;
  if (valued) {
    const grade = gradeLoss(chosen);
    return {
      matched: grade === "best",
      badMove: grade === "mistake",
      loss: chosen,
    };
  }
  const grade = gradeProbability(chosen, Math.max(...scores.values()));
  return { matched: grade === "top", badMove: grade === "bad", loss: null };
}

/**
 * 席ごとに、評価した判断の数・一致した数・悪手の数と、平均損失を返す。どれも候補の行から直接数える。
 *
 * @param roundIndex 数える局。省くと対局全体を数える
 */
export function summarizePlayerDecisions(
  model: Pick<ReplayModel, "rounds" | "temperature">,
  roundIndex?: number,
): PlayerDecisionSummary[] {
  const valued = model.temperature !== undefined;
  const seats = model.rounds[0]!.seats;
  const players = Array.from({ length: seats }, () => ({
    reviewed: 0,
    matched: 0,
    badMoves: 0,
    valued: 0,
    totalLoss: 0,
  }));
  const rounds =
    roundIndex === undefined ? model.rounds : [model.rounds[roundIndex]!];
  for (const round of rounds) {
    for (const step of round.steps) {
      if (!step.decision) continue;
      const judgement = judgeDecision(step.set, valued);
      if (judgement === null) continue;
      const stats = players[step.actor]!;
      stats.reviewed++;
      if (judgement.matched) stats.matched++;
      if (judgement.badMove) stats.badMoves++;
      if (judgement.loss !== null) {
        stats.valued++;
        stats.totalLoss += judgement.loss;
      }
    }
  }
  return players.map(({ valued: count, totalLoss, ...counts }) => ({
    ...counts,
    meanLoss: count === 0 ? null : totalLoss / count,
  }));
}
