import type { TableState } from "@epsilon-reviewer/protocol/result";
import {
  useCallback,
  useEffect,
  useMemo,
  useReducer,
  type Dispatch,
} from "react";
import { readCandidates, type Candidate } from "../document/candidates.ts";
import { judgeDecisions, type Judgement } from "../document/judgement.ts";
import {
  playbackReducer,
  playbackStart,
  type PlaybackAction,
  type PlaybackState,
} from "../document/playback.ts";
import type { Decision, Game, Position, Round } from "../document/types.ts";

const AUTOPLAY_INTERVAL_MS = 850;

export interface Playback extends PlaybackState {
  readonly game: Game;
  /** 対局の全ての判断の評価。 */
  readonly judgements: readonly Judgement[];
  readonly position: Position;
  readonly round: Round;
  /** 今の位置の局面。 */
  readonly table: TableState;
  /** 見ている席の判断。無ければ null。 */
  readonly decision: Decision | null;
  readonly candidates: readonly Candidate[];
  readonly canPrevious: boolean;
  readonly canNext: boolean;
  readonly canPlay: boolean;
  /** 結果の位置でも、再生の操作と解析の内容を使えるか。使えない形では、その間は結果の画面だけを操作する。 */
  readonly controlsOnResults: boolean;
  readonly dispatch: Dispatch<PlaybackAction>;
  move(delta: 1 | -1): void;
  /** 再生と一時停止を切り替える。controlsOnResults なら、結果の位置からは次の局の始めへ進んで再生する。 */
  togglePlay(): void;
  /** その席の手牌が見えているか。 */
  sees(seat: number): boolean;
}

/** @param initialSeat 最初に見る席 */
export function usePlayback(
  game: Game,
  initialSeat: number,
  controlsOnResults: boolean,
): Playback {
  const { positions, rounds, temperature } = game;
  const reducer = useMemo(() => playbackReducer(positions), [positions]);
  const [state, dispatch] = useReducer(reducer, {
    index: 0,
    seat: initialSeat,
    reveal: true,
    playing: false,
    animateDraw: false,
  });
  const { index, seat, reveal, playing } = state;
  const position = positions[index]!;
  const round = rounds[position.round]!;
  const decision =
    position.decisions.find((decision) => decision.seat === seat) ?? null;
  const judgements = useMemo(() => judgeDecisions(game), [game]);
  const candidates = useMemo(
    () => (decision ? readCandidates(decision.set, temperature) : []),
    [decision, temperature],
  );
  const move = useCallback(
    (delta: 1 | -1) => dispatch({ type: "step", delta }),
    [],
  );
  const togglePlay = useCallback(
    () => dispatch({ type: "toggle", fromResults: controlsOnResults }),
    [controlsOnResults],
  );
  useEffect(() => {
    if (!playing) return;
    const timer = setInterval(
      () => dispatch({ type: "tick" }),
      AUTOPLAY_INTERVAL_MS,
    );
    return () => clearInterval(timer);
  }, [playing]);
  return {
    ...state,
    game,
    judgements,
    position,
    round,
    table: round.tables[position.frame]!,
    decision,
    candidates,
    canPrevious: index > 0,
    canNext: index < positions.length - 1,
    canPlay: playbackStart(positions, index, controlsOnResults) !== null,
    controlsOnResults,
    dispatch,
    move,
    togglePlay,
    sees: (other) => reveal || other === seat,
  };
}
