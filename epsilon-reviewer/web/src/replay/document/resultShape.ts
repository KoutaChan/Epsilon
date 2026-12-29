import {
  actionOf,
  CALL_TYPES,
  isActionId,
} from "@epsilon-reviewer/protocol/actions";
import {
  REWARD_UNITS,
  type RankReward,
  type RecordSummary,
} from "@epsilon-reviewer/protocol/model";
import {
  EVENT_KINDS,
  RESULT_FORMAT,
  type CandidateRow,
  type DecisionStep,
  type EventStep,
  type Meld,
  type PlayerDelta,
  type PlayerState,
  type ResultDocument,
  type ResultModel,
  type RiverTile,
  type RoundDocument,
  type RoundOutcome,
  type Splice,
  type StateDelta,
  type Step,
  type TableState,
  type WinDetails,
  type Yaku,
} from "@epsilon-reviewer/protocol/result";
import { isTileCode } from "@epsilon-reviewer/protocol/tiles";
import { isFields } from "@epsilon-reviewer/protocol/values";
import {
  count,
  fail,
  fields,
  flag,
  integer,
  list,
  nullable,
  number,
  oneOf,
  optional,
  positive,
  text,
  where,
  type Shape,
} from "./shape.ts";
import type { WinOutcome } from "./types.ts";

// 解析結果の文書（protocol/result.ts）のうち、再生が使うフィールドの形。

type Header = Pick<ResultDocument, "format" | "temperature" | "model"> & {
  record: Pick<RecordSummary, "names" | "finalScores">;
};

/** 文書の、局のほかの部分。 */
export const resultHeader: Shape<Header> = fields<Header>({
  format: oneOf([RESULT_FORMAT]),
  temperature: optional(positive),
  model: fields<ResultModel>({
    modelId: text,
    revision: text,
    displayName: text,
    version: text,
    reward: optional(
      fields<RankReward>({
        unit: oneOf(REWARD_UNITS),
        scale: positive,
        ranks: list(number),
      }),
    ),
  }),
  record: where(
    fields<Header["record"]>({
      names: where(
        list(text),
        (names) => names.length === 3 || names.length === 4,
        "must name three or four players",
      ),
      finalScores: list(integer),
    }),
    ({ names, finalScores }) => names.length === finalScores.length,
    "must have a final score for every player",
  ),
});

const tile: Shape<string> = (value) =>
  isTileCode(value) ? value : fail(`must be a tile, not ${String(value)}`);
const tiles = list(tile);

/** 付いているときだけ書く印。 */
const mark = optional(oneOf([true]));
const riverTile = fields<RiverTile>({
  tile,
  tsumogiri: mark,
  riichi: mark,
  called: mark,
});

const MELD_SIZES: Readonly<Record<Meld["type"], number>> = {
  CHI: 3,
  PON: 3,
  DAIMINKAN: 4,
  ANKAN: 4,
  KAKAN: 4,
};

function meldShape(seats: number): Shape<Meld> {
  const shape = fields<Meld>({
    type: oneOf(Object.keys(MELD_SIZES) as Meld["type"][]),
    tiles,
    from: integer,
    calledIndex: integer,
    addedIndex: integer,
  });
  const within = (index: number, size: number) => index >= 0 && index < size;
  return where(
    shape,
    ({ type, tiles, from, calledIndex, addedIndex }) =>
      tiles.length === MELD_SIZES[type] &&
      (type === "ANKAN"
        ? from === -1 && calledIndex === -1
        : within(from, seats) && within(calledIndex, tiles.length)) &&
      (type === "KAKAN"
        ? within(addedIndex, tiles.length) && addedIndex !== calledIndex
        : addedIndex === -1),
    "must be a meld with its called and added tiles in place",
  );
}

function splice<T>(item: Shape<T>): Shape<Splice<T>> {
  return (value) => {
    if (!Array.isArray(value)) fail("must be a splice");
    const [index, removed, ...values] = value as unknown[];
    count(index);
    count(removed);
    values.forEach(item);
    return value as unknown as Splice<T>;
  };
}

const winDetails = fields<WinDetails>({
  han: count,
  fu: optional(count),
  points: count,
  yakuman: count,
  yaku: list(fields<Yaku>({ code: text, han: count, yakuman: count })),
  uraIndicators: optional(tiles),
});

function candidateRow(valued: boolean): Shape<CandidateRow> {
  const score = valued
    ? where(number, (value) => value >= 0, "must hold a loss of 0 or more")
    : where(
        number,
        (value) => value >= 0 && value <= 1,
        "must hold a probability from 0 to 1",
      );
  const calledTiles = where(
    tiles,
    (value) => value.length > 0,
    "must hold the tiles of its call",
  );
  return (value) => {
    if (!Array.isArray(value)) fail("must be a candidate");
    const [actionId, amount, ...called] = value as unknown[];
    if (!isActionId(actionId)) fail("must start with an action number");
    score(amount);
    if (called.length !== (CALL_TYPES.has(actionOf(actionId).type) ? 1 : 0))
      fail("must hold tiles if it is a call, and only then");
    called.forEach(calledTiles);
    return value as unknown as CandidateRow;
  };
}

/**
 * 1 局の形。
 *
 * @param seats 人数
 * @param valued 候補の値が損失か。違えば確率
 */
export function roundShape(
  seats: number,
  valued: boolean,
): Shape<RoundDocument> {
  const seat = where(
    count,
    (value) => value < seats,
    `must be a seat of the ${seats} players`,
  );
  const meld = meldShape(seats);
  const nuki = where(count, (value) => value <= 4, "must be four at most");
  const table = fields<TableState>({
    players: where(
      list(
        fields<PlayerState>({
          score: integer,
          riichi: flag,
          hand: tiles,
          draw: nullable(tile),
          river: list(riverTile),
          melds: list(meld),
          nuki,
        }),
      ),
      (players) => players.length === seats,
      "must have a player for every seat",
    ),
    dora: tiles,
    honba: count,
    kyotaku: count,
    remaining: count,
    activeSeat: seat,
  });
  const delta = fields<StateDelta>({
    players: optional(
      list(
        fields<PlayerDelta>({
          seat,
          score: optional(integer),
          riichi: optional(flag),
          hand: optional(splice(tile)),
          draw: optional(nullable(tile)),
          river: optional(splice(riverTile)),
          melds: optional(splice(meld)),
          nuki: optional(nuki),
        }),
      ),
    ),
    dora: optional(splice(tile)),
    honba: optional(count),
    kyotaku: optional(count),
    remaining: optional(count),
    activeSeat: optional(seat),
  });
  const win = fields<WinOutcome>({
    type: oneOf(["hora"]),
    actor: seat,
    target: seat,
    winningTile: tile,
    details: optional(winDetails),
  });
  const draw = fields<Exclude<RoundOutcome, WinOutcome>>({
    type: oneOf(["ryukyoku"]),
  });
  const outcome: Shape<RoundOutcome> = (value) =>
    isFields(value) && value.type === "hora" ? win(value) : draw(value);
  const event = where(
    fields<EventStep>({
      event: oneOf(EVENT_KINDS),
      actor: optional(seat),
      delta: optional(delta),
      outcome: optional(outcome),
    }),
    (step) =>
      step.event === "hora" || step.event === "ryukyoku"
        ? step.outcome?.type === step.event
        : step.outcome === undefined,
    "must carry an outcome only when it ends the round",
  );
  const decision = where(
    fields<DecisionStep>({
      seat,
      candidates: list(candidateRow(valued)),
      chosen: optional(count),
    }),
    ({ candidates, chosen = 0 }) => chosen < candidates.length,
    "must have candidates and choose one of them",
  );
  const step: Shape<Step> = (value) =>
    isFields(value) && value.event === undefined
      ? decision(value)
      : event(value);
  return fields<RoundDocument>({
    roundIndex: count,
    honba: count,
    dealer: seat,
    firstEvent: count,
    start: table,
    steps: where(
      list(step),
      ([first]) =>
        first !== undefined &&
        "event" in first &&
        first.event === "start_kyoku",
      "must begin with start_kyoku",
    ),
  });
}
