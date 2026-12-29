import type { Timelines } from "./timeline.ts";

export interface PlaybackState {
  readonly roundIndex: number;
  readonly stepIndex: number;
  readonly seat: number;
  readonly reveal: boolean;
  readonly playing: boolean;
  readonly animateDraw: boolean;
}
export type PlaybackAction =
  | {
      type: "step";
      delta: number;
      timelines: Timelines;
      automatic?: boolean;
    }
  | { type: "round"; index: number }
  | { type: "seat"; seat: number }
  | { type: "seek"; index: number }
  | { type: "jump"; roundIndex: number; stepIndex: number }
  | { type: "reveal"; reveal: boolean }
  | { type: "play"; timelines: Timelines; fromResults?: boolean }
  | { type: "pause" };

/**
 * 再生を始めたときに再生する位置。卓の位置ではその位置から始める。fromResults なら、局の精算の位置からも、次の位置が
 * 卓（次の局の初め）であればそこへ進んで始める。先に進める位置が無いなど、始められなければ null。
 */
export function playbackStart(
  timelines: Timelines,
  roundIndex: number,
  stepIndex: number,
  fromResults = false,
): { roundIndex: number; stepIndex: number } | null {
  const hasNext = (round: number, step: number) =>
    round < timelines.length - 1 || step < timelines[round]!.length - 1;
  if (timelines[roundIndex]![stepIndex]!.kind === "table")
    return hasNext(roundIndex, stepIndex) ? { roundIndex, stepIndex } : null;
  if (!fromResults || !hasNext(roundIndex, stepIndex)) return null;
  const next =
    stepIndex < timelines[roundIndex]!.length - 1
      ? { roundIndex, stepIndex: stepIndex + 1 }
      : { roundIndex: roundIndex + 1, stepIndex: 0 };
  return timelines[next.roundIndex]![next.stepIndex]!.kind === "table" &&
    hasNext(next.roundIndex, next.stepIndex)
    ? next
    : null;
}

export function playbackReducer(
  state: PlaybackState,
  action: PlaybackAction,
): PlaybackState {
  switch (action.type) {
    case "step": {
      const { timelines } = action;
      let roundIndex = state.roundIndex;
      let stepIndex = state.stepIndex;
      const direction = Math.sign(action.delta);
      for (let remaining = Math.abs(action.delta); remaining > 0; remaining--) {
        // 自動再生は精算の画面や対局の結果の画面で止め、その先は手で進めてもらう。
        if (
          action.automatic &&
          timelines[roundIndex]![stepIndex]!.kind !== "table"
        )
          break;
        if (direction > 0) {
          if (stepIndex < timelines[roundIndex]!.length - 1) stepIndex++;
          else if (roundIndex < timelines.length - 1) {
            roundIndex++;
            stepIndex = 0;
          } else break;
        } else if (direction < 0) {
          if (stepIndex > 0) stepIndex--;
          else if (roundIndex > 0) {
            roundIndex--;
            stepIndex = timelines[roundIndex]!.length - 1;
          } else break;
        }
      }
      const position = timelines[roundIndex]![stepIndex]!;
      const moved =
        roundIndex !== state.roundIndex || stepIndex !== state.stepIndex;
      const hasNext =
        roundIndex < timelines.length - 1 ||
        stepIndex < timelines[roundIndex]!.length - 1;
      return {
        ...state,
        roundIndex,
        stepIndex,
        playing:
          Boolean(action.automatic) && position.kind === "table" && hasNext,
        animateDraw: action.delta === 1 && moved && position.kind === "table",
      };
    }
    case "round":
      return {
        ...state,
        roundIndex: action.index,
        stepIndex: 0,
        playing: false,
        animateDraw: false,
      };
    case "seat":
      return {
        ...state,
        seat: action.seat,
        playing: false,
        animateDraw: false,
      };
    case "seek":
      return {
        ...state,
        stepIndex: action.index,
        playing: false,
        animateDraw: false,
      };
    case "jump":
      return {
        ...state,
        roundIndex: action.roundIndex,
        stepIndex: action.stepIndex,
        playing: false,
        animateDraw: false,
      };
    case "reveal":
      return { ...state, reveal: action.reveal, animateDraw: false };
    case "play": {
      const start = state.playing
        ? null
        : playbackStart(
            action.timelines,
            state.roundIndex,
            state.stepIndex,
            action.fromResults,
          );
      if (start === null) return { ...state, playing: false };
      const moved =
        start.roundIndex !== state.roundIndex ||
        start.stepIndex !== state.stepIndex;
      return {
        ...state,
        ...start,
        playing: true,
        animateDraw: moved ? false : state.animateDraw,
      };
    }
    case "pause":
      return { ...state, playing: false };
  }
}
