import { useMemo } from "react";
import {
  decisionMarks,
  nearestMark,
  type DecisionMark,
} from "../document/decisionMarks.ts";
import type { Timelines } from "../document/timeline.ts";
import type { Playback } from "./usePlayback.ts";

/** 見ている席の、今の位置の前後にある悪手と AI の最善と違う判断。無い向きは null。 */
export interface DecisionJumps {
  readonly previousBadMove: DecisionMark | null;
  readonly nextBadMove: DecisionMark | null;
  readonly previousMismatch: DecisionMark | null;
  readonly nextMismatch: DecisionMark | null;
}

/** 見ている席の悪手と AI の最善と違う判断を対局全体から集め、今の位置の前後でいちばん近い物を返す。 */
export function useDecisionJumps(
  playback: Pick<Playback, "model" | "seat" | "roundIndex" | "stepIndex">,
  timelines: Timelines,
): DecisionJumps {
  const { model, seat, roundIndex, stepIndex } = playback;
  const marks = useMemo(
    () => decisionMarks(timelines, seat, model.temperature !== undefined),
    [timelines, seat, model.temperature],
  );
  return useMemo(
    () => ({
      previousBadMove: nearestMark(marks.badMoves, roundIndex, stepIndex, -1),
      nextBadMove: nearestMark(marks.badMoves, roundIndex, stepIndex, 1),
      previousMismatch: nearestMark(
        marks.mismatches,
        roundIndex,
        stepIndex,
        -1,
      ),
      nextMismatch: nearestMark(marks.mismatches, roundIndex, stepIndex, 1),
    }),
    [marks, roundIndex, stepIndex],
  );
}
