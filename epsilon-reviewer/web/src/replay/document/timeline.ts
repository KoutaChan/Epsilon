import type {
  RoundDocument,
  RoundOutcome,
  Splice,
  StateDelta,
  TableState,
} from "@epsilon-reviewer/protocol/result";
import { describeEvent } from "./events.ts";
import { fail, inside } from "./shape.ts";
import type { Decision, GameEvent, Position, Stage } from "./types.ts";

interface OpenPosition extends Position {
  frame: number;
  readonly decisions: Decision[];
  readonly outcomes: RoundOutcome[];
}

/**
 * 局の手順を始めから順に適用し、局面と再生の位置を作る。
 *
 * @param round 局の番号
 * @param last 対局の最後の局か。最後の局の後ろには、対局の結果の位置を付ける
 */
export function readTimeline(
  document: RoundDocument,
  round: number,
  last: boolean,
): {
  readonly tables: readonly TableState[];
  readonly positions: readonly Position[];
} {
  const tables = [document.start];
  const positions: OpenPosition[] = [];
  let eventIndex = document.firstEvent;
  let gameEnd: GameEvent | null = null;

  const open = (stage: Stage, event: GameEvent): OpenPosition => {
    const position: OpenPosition = {
      stage,
      round,
      event,
      frame: event.frame,
      decisions: [],
      outcomes: [],
    };
    positions.push(position);
    return position;
  };

  for (const [index, step] of document.steps.entries()) {
    const current = positions.at(-1);
    if (!("event" in step)) {
      if (current!.decisions.length === 0) current!.frame = tables.length - 1;
      current!.decisions.push({ seat: step.seat, eventIndex, set: step });
      continue;
    }
    eventIndex++;
    const { event: kind, actor: seat = -1, delta, outcome } = step;
    const before = tables.at(-1)!;
    if (delta)
      tables.push(
        inside(`.steps[${index}].delta`, () => applyDelta(before, delta)),
      );
    const frame = tables.length - 1;
    const event: GameEvent = {
      kind,
      seat,
      frame,
      ...inside(`.steps[${index}]`, () =>
        describeEvent(step, before, tables[frame]!),
      ),
    };
    switch (kind) {
      // 同じ牌へのダブロン・トリロンは、1 つの精算の位置にまとめる。
      case "hora":
      case "ryukyoku": {
        const settled =
          current?.stage === "round-result"
            ? current
            : open("round-result", event);
        settled.frame = frame;
        settled.outcomes.push(outcome!);
        break;
      }
      case "end_kyoku":
        if (current?.stage === "round-result") current.frame = frame;
        break;
      case "end_game":
        gameEnd = event;
        break;
      case "reach":
        break;
      // 判断のある位置では、変わる前の選択率と変わった後の局面を同じ画面に出さないように、新しい位置を作る。
      case "reach_accepted":
      case "dora":
        if (current?.decisions.length === 0) current.frame = frame;
        else open("table", event);
        break;
      default:
        open("table", event);
    }
  }
  if (last && (gameEnd || positions.at(-1)!.stage === "round-result"))
    open(
      "match-result",
      gameEnd ?? {
        kind: "end_game",
        seat: -1,
        frame: tables.length - 1,
        action: "event.end_game",
        tiles: [],
      },
    );
  return { tables, positions };
}

function applyDelta(
  table: TableState,
  { players: changes = [], dora, ...values }: StateDelta,
): TableState {
  let players = table.players;
  for (const { seat, hand, river, melds, ...values } of changes)
    players = players.map((player, index) =>
      index === seat
        ? {
            ...player,
            ...values,
            hand: applySplice(player.hand, hand),
            river: applySplice(player.river, river),
            melds: applySplice(player.melds, melds),
          }
        : player,
    );
  return { ...table, ...values, players, dora: applySplice(table.dora, dora) };
}

function applySplice<T>(
  entries: readonly T[],
  splice: Splice<T> | undefined,
): readonly T[] {
  if (splice === undefined) return entries;
  const [index, removed, ...values] = splice;
  if (index + removed > entries.length)
    fail("must not replace entries past the end of a list");
  return [
    ...entries.slice(0, index),
    ...values,
    ...entries.slice(index + removed),
  ];
}
