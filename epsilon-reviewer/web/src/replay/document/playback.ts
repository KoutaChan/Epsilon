import type { Position } from "./types.ts";

export interface PlaybackState {
  /** 今の位置（Game.positions の番号）。 */
  readonly index: number;
  /** 見ている席。 */
  readonly seat: number;
  /** ほかの席の手牌も表にするか。 */
  readonly reveal: boolean;
  /** 自動で進めているか。 */
  readonly playing: boolean;
  /** 卓に着いたツモ牌を動かして見せるか。1 つ進めて卓の位置に着いたときだけ動かす。 */
  readonly animateDraw: boolean;
}

export type PlaybackAction =
  | { type: "step"; delta: 1 | -1 }
  /** 自動で 1 つ進める。止まっていれば進めない。 */
  | { type: "tick" }
  | { type: "go"; index: number }
  | { type: "seat"; seat: number }
  | { type: "reveal"; reveal: boolean }
  /** 再生と一時停止を切り替える。fromResults の意味は playbackStart と同じ。 */
  | { type: "toggle"; fromResults: boolean }
  | { type: "pause" };

/**
 * 再生を始めたときに再生する位置。始められなければ null。卓の位置ではその位置から始める。
 *
 * @param fromResults 結果の位置からも、次の位置が卓（次の局の始め）なら、そこへ進んで始められるか
 */
export function playbackStart(
  positions: readonly Position[],
  index: number,
  fromResults: boolean,
): number | null {
  const canStart = (at: number) =>
    positions[at]?.stage === "table" && at < positions.length - 1;
  if (canStart(index)) return index;
  return fromResults &&
    positions[index]!.stage !== "table" &&
    canStart(index + 1)
    ? index + 1
    : null;
}

/** 自動の再生は、結果の位置に着くと止まる。 */
export function playbackReducer(positions: readonly Position[]) {
  const last = positions.length - 1;
  const move = (state: PlaybackState, delta: 1 | -1, playing: boolean) => {
    const index = Math.min(Math.max(state.index + delta, 0), last);
    const onTable = positions[index]!.stage === "table";
    return {
      ...state,
      index,
      playing: playing && onTable && index < last,
      animateDraw: index > state.index && onTable,
    };
  };
  return (state: PlaybackState, action: PlaybackAction): PlaybackState => {
    switch (action.type) {
      case "step":
        return move(state, action.delta, false);
      case "tick":
        return state.playing ? move(state, 1, true) : state;
      case "go":
        return {
          ...state,
          index: action.index,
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
      case "reveal":
        return { ...state, reveal: action.reveal, animateDraw: false };
      case "toggle": {
        const start = state.playing
          ? null
          : playbackStart(positions, state.index, action.fromResults);
        if (start === null) return { ...state, playing: false };
        return {
          ...state,
          index: start,
          playing: true,
          animateDraw: state.animateDraw && start === state.index,
        };
      }
      case "pause":
        return { ...state, playing: false };
    }
  };
}
