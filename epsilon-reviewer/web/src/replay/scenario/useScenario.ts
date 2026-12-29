import type { TableState } from "@epsilon-reviewer/protocol/result";
import type {
  ScenarioAnswer,
  ScenarioQuery,
  ScenarioWarning,
} from "@epsilon-reviewer/protocol/scenario";
import { useEffect, useMemo, useState } from "react";
import { readCandidates, type Candidate } from "../document/candidates.ts";
import type { Playback } from "../playback/usePlayback.ts";
import {
  arrangeHand,
  changedSpots,
  scenarioEdits,
  spotKey,
  type Spot,
} from "./edit.ts";
import type { ScenarioBase } from "./limits.ts";

/** もしもの局面の解析をサーバに頼む関数。 */
export type EvaluateScenario = (
  query: ScenarioQuery,
  signal: AbortSignal,
) => Promise<ScenarioAnswer>;

/** サーバへの 1 つの要求の結果。 */
type Evaluation =
  | { readonly status: "loading" }
  | {
      readonly status: "done";
      readonly candidates: readonly Candidate[];
      readonly warnings: readonly ScenarioWarning[];
      /** 鳴いた後の局面。変えた局面そのものの解析では undefined。 */
      readonly table: TableState | undefined;
    }
  | { readonly status: "error"; readonly error: unknown };

const LOADING: Evaluation = { status: "loading" };

/** 1 つの判断に加えた変更と、その解析。画面を閉じるまで判断ごとに覚えておく。 */
interface Draft {
  /** 変えた後の局面。手牌の並びは、判断の局面のまま。 */
  readonly table: TableState;
  /** 変えた局面の解析と、解析したときの変更（scenarioEdits の JSON）。 */
  readonly analysis: {
    readonly edits: string;
    readonly result: Evaluation;
  } | null;
  /** 他家の打牌に鳴いた後の打牌の解析と、その鳴きの候補。 */
  readonly branch: {
    readonly call: Candidate;
    readonly result: Evaluation;
  } | null;
}

/** 1 つの判断の見せ方。 */
interface View {
  /** 判断のある位置と席。 */
  readonly key: string;
  /** 編集の吹き出しを開いている所。 */
  readonly selection: Spot | null;
  /** 変えた局面の代わりに、元の局面を見ているか。 */
  readonly original: boolean;
}
/** 変えた局面を、どこも選ばずに見る見せ方。 */
const EDITED = { selection: null, original: false } as const;

/**
 * 変えた局面の解析の状態。変更が無い（idle）、解析できる（ready）、解析中、今の変更を解析済み（done）、解析した後に
 * 変更した（stale）、今の変更の解析に失敗した（error）。
 */
export type ScenarioStatus =
  | "idle"
  | "ready"
  | "loading"
  | "done"
  | "stale"
  | "error";

/** 局面を編集している間の、変えられる所と変えた後の局面。 */
export interface Editing {
  readonly base: ScenarioBase;
  /** 変えた後の局面。手牌の並びは、判断の局面のまま。 */
  readonly table: TableState;
  /** 画面に出す手牌の位置ごとの、判断の局面での位置。 */
  readonly handOrigins: readonly number[];
  /** 編集の吹き出しを開いている所。 */
  readonly selection: Spot | null;
  select(spot: Spot | null): void;
  /** 変えた後の局面を入れ替える。 */
  change(table: TableState): void;
}

export interface Scenario {
  /** 解析結果を出したモデルで、もしもを解析できるか。 */
  readonly available: boolean;
  readonly active: boolean;
  /** 見ている席の判断がある位置か。無い位置では、もしもを始められず、変える所も無い。 */
  readonly hasDecision: boolean;
  /** もしもを始める。始めていれば終える。 */
  toggle(): void;
  /** 卓に出す局面。 */
  readonly table: TableState;
  readonly candidates: readonly Candidate[];
  /** もしもの候補と比べる、元の局面の候補。比べていなければ null。 */
  readonly comparison: readonly Candidate[] | null;
  readonly warnings: readonly ScenarioWarning[];
  /** 候補の欄の状態。始めていなければ undefined。 */
  readonly listStatus: ScenarioStatus | undefined;
  readonly status: ScenarioStatus;
  /** 変えた所（spotKey）。 */
  readonly changed: ReadonlySet<string>;
  /** 今の変更での要求の失敗。無ければ null。addsKita は、北抜きを増やした局面そのものの解析が失敗したか。 */
  readonly failure: {
    readonly error: unknown;
    readonly addsKita: boolean;
  } | null;
  /** 元の局面を見ているか。 */
  readonly original: boolean;
  toggleOriginal(): void;
  analyse(): void;
  revertAll(): void;
  /** 編集できる間だけある。元の局面や、鳴いた後の打牌を見ている間は null。 */
  readonly editing: Editing | null;
  /** チー・ポンの候補から、鳴いた後の打牌へ進む。変えた局面を解析していない間は、その局面の候補が無いので null。 */
  readonly branchTo: ((call: Candidate) => void) | null;
  /** 鳴いた後の打牌を見ている間の、その鳴きと、解析が済んだか。 */
  readonly branch: {
    readonly call: Candidate;
    readonly done: boolean;
    leave(): void;
  } | null;
}

const NO_WARNINGS: readonly ScenarioWarning[] = [];

const finished = (result: Evaluation | undefined) =>
  result?.status === "done" ? result : null;
const failed = (result: Evaluation | undefined) =>
  result?.status === "error" ? result : null;

/** @param evaluate 無ければ、もしもは始められない */
export function useScenario(
  playback: Playback,
  evaluate: EvaluateScenario | null,
): Scenario {
  const { game, round, index, seat, decision, dispatch } = playback;
  const original = playback.table;
  const [active, setActive] = useState(false);
  const [drafts, setDrafts] = useState<ReadonlyMap<string, Draft>>(
    () => new Map(),
  );
  const requests = useRequests(evaluate);

  const key = `${index}:${seat}`;
  const [view, setView] = useState<View>({ key, ...EDITED });
  // 選んでいる所も、元の局面を見ているかも、ほかの位置へは持ち越さない。
  if (view.key !== key) setView({ key, ...EDITED });
  const show = (change: Partial<View> = {}) =>
    setView({ key, ...EDITED, ...change });

  const draft = drafts.get(key) ?? {
    table: original,
    analysis: null,
    branch: null,
  };
  const { table, analysis } = draft;

  const changed = useMemo(
    () => new Set(changedSpots(original, table).map(spotKey)),
    [original, table],
  );
  const edits = useMemo(
    () => JSON.stringify(scenarioEdits(original, table)),
    [original, table],
  );
  const arranged = useMemo(() => arrangeHand(table, seat), [table, seat]);
  const base = useMemo(
    (): ScenarioBase => ({
      round,
      seat,
      table: original,
      trigger: game.positions[index]!.event,
      drawn: new Set(
        game.positions
          .slice(round.first, index + 1)
          .filter(({ event }) => event.kind === "tsumo")
          .map(({ event }) => event.seat),
      ),
    }),
    [game, round, index, seat, original],
  );

  const showsEdited = active && decision !== null && !view.original;
  const callFailure = failed(draft.branch?.result);
  const branch = showsEdited && !callFailure ? draft.branch : null;
  const afterCall = finished(branch?.result);
  const status = analysisStatus(changed.size > 0, edits, analysis);
  const analysed =
    showsEdited && status === "done" ? finished(analysis?.result) : null;
  const shown = afterCall ?? analysed;
  const failure =
    callFailure ?? (status === "error" ? failed(analysis?.result) : null);

  const write = (change: Partial<Draft>) =>
    setDrafts((previous) =>
      new Map(previous).set(key, {
        ...(previous.get(key) ?? draft),
        ...change,
      }),
    );
  const query = (call?: Candidate): ScenarioQuery => ({
    round: round.index,
    eventIndex: decision!.eventIndex,
    seat,
    edits: scenarioEdits(original, table),
    ...(call && { call: call.actionId }),
  });

  return {
    available: evaluate !== null,
    active,
    hasDecision: decision !== null,
    toggle: () => {
      if (!active) dispatch({ type: "pause" });
      setActive(!active);
      show();
    },
    table: afterCall?.table ?? (showsEdited ? arranged.table : original),
    candidates: shown?.candidates ?? playback.candidates,
    comparison: analysed && !branch ? playback.candidates : null,
    warnings: shown?.warnings ?? NO_WARNINGS,
    listStatus: !active
      ? undefined
      : branch?.result.status === "loading"
        ? "loading"
        : status,
    status,
    changed,
    failure: failure && {
      error: failure.error,
      addsKita:
        !callFailure &&
        table.players.some(
          ({ nuki }, seat) => nuki > original.players[seat]!.nuki,
        ),
    },
    original: view.original,
    toggleOriginal: () => show({ original: !view.original }),
    analyse: () => {
      write({ analysis: { edits, result: LOADING } });
      requests.send(`${key}:analysis`, query(), (result) =>
        write({ analysis: { edits, result } }),
      );
    },
    revertAll: () => {
      requests.cancel(`${key}:analysis`);
      requests.cancel(`${key}:branch`);
      setDrafts((previous) => {
        const drafts = new Map(previous);
        drafts.delete(key);
        return drafts;
      });
      show();
    },
    editing:
      showsEdited && !branch
        ? {
            base,
            table,
            handOrigins: arranged.origins,
            selection: view.selection,
            select: (selection) => show({ selection }),
            change: (table) => {
              // 鳴いた後の解析は、変える前の局面の物なので捨てる。
              requests.cancel(`${key}:branch`);
              write({ table, branch: null });
            },
          }
        : null,
    branchTo:
      showsEdited && !branch && (status === "idle" || status === "done")
        ? (call) => {
            show();
            write({ branch: { call, result: LOADING } });
            requests.send(`${key}:branch`, query(call), (result) =>
              write({ branch: { call, result } }),
            );
          }
        : null,
    branch: branch && {
      call: branch.call,
      done: branch.result.status === "done",
      leave: () => {
        requests.cancel(`${key}:branch`);
        write({ branch: null });
      },
    },
  };
}

function analysisStatus(
  changed: boolean,
  edits: string,
  analysis: Draft["analysis"],
): ScenarioStatus {
  if (analysis?.result.status === "loading") return "loading";
  if (!changed) return "idle";
  if (analysis === null) return "ready";
  if (analysis.edits === edits) return analysis.result.status;
  return analysis.result.status === "done" ? "stale" : "ready";
}

/** もしもの要求。同じ slot の前の要求と、画面を閉じた後の要求は取り消し、取り消した要求の結果は渡さない。 */
function useRequests(evaluate: EvaluateScenario | null) {
  const [pending] = useState(() => new Map<string, AbortController>());
  useEffect(
    () => () => {
      for (const controller of pending.values()) controller.abort();
    },
    [pending],
  );
  const cancel = (slot: string) => pending.get(slot)?.abort();
  const send = (
    slot: string,
    query: ScenarioQuery,
    settle: (result: Evaluation) => void,
  ) => {
    cancel(slot);
    const controller = new AbortController();
    pending.set(slot, controller);
    evaluate!(query, controller.signal)
      .then(
        (answer): Evaluation => ({
          status: "done",
          candidates: readCandidates(answer, answer.temperature),
          warnings: answer.warnings,
          table: answer.table,
        }),
      )
      .catch((error: unknown): Evaluation => ({ status: "error", error }))
      .then((result) => {
        if (!controller.signal.aborted) settle(result);
      });
  };
  return { send, cancel };
}
