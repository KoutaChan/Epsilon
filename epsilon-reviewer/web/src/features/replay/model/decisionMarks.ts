import { judgeDecision } from "./decisionStats.ts";
import type { Timelines } from "./timeline.ts";

/** 再生の中の位置（局の番号と、その局の中の位置）。 */
export interface DecisionMark {
  readonly roundIndex: number;
  readonly stepIndex: number;
}

/** 1 つの席の、AI の最善と違う判断と悪手の位置。どちらも対局の順に並ぶ。 */
export interface DecisionMarks {
  readonly mismatches: readonly DecisionMark[];
  readonly badMoves: readonly DecisionMark[];
}

/**
 * 席の判断のうち、AI の最善と一致しなかった物と悪手の位置を集める。判定は解析の指標（一致率・悪手率）と同じで、
 * 同じ牌の手出しとツモ切りは 1 つの打牌として比べる。
 *
 * @param valued モデルが価値を推定するか
 */
export function decisionMarks(
  timelines: Timelines,
  seat: number,
  valued: boolean,
): DecisionMarks {
  const mismatches: DecisionMark[] = [],
    badMoves: DecisionMark[] = [];
  timelines.forEach((positions, roundIndex) =>
    positions.forEach((position, stepIndex) => {
      const decision = position.decisions.find((entry) => entry.actor === seat);
      const judgement = decision && judgeDecision(decision.set, valued);
      if (!judgement) return;
      if (!judgement.matched) mismatches.push({ roundIndex, stepIndex });
      if (judgement.badMove) badMoves.push({ roundIndex, stepIndex });
    }),
  );
  return { mismatches, badMoves };
}

/** 今の位置より前（direction が −1）か後（+1）で、いちばん近い印。無ければ null。 */
export function nearestMark(
  marks: readonly DecisionMark[],
  roundIndex: number,
  stepIndex: number,
  direction: -1 | 1,
): DecisionMark | null {
  const order = (mark: DecisionMark) =>
    Math.sign(mark.roundIndex - roundIndex) ||
    Math.sign(mark.stepIndex - stepIndex);
  if (direction > 0) return marks.find((mark) => order(mark) > 0) ?? null;
  for (let index = marks.length - 1; index >= 0; index--)
    if (order(marks[index]!) < 0) return marks[index]!;
  return null;
}
