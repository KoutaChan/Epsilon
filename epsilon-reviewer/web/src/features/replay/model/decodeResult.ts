import { isFields, type Fields } from "@epsilon-reviewer/protocol/values";
import {
  isRankReward,
  type RecordSummary,
} from "@epsilon-reviewer/protocol/model";
import {
  CALL_TYPES,
  EVENT_KINDS,
  MAXIMUM_ACTION_ID,
  RESULT_FORMAT,
  actionOf,
  type CandidateSet,
  type DecisionStep as WireDecision,
  type EventKind,
  type Meld,
  type ResultModel,
  type RiverTile,
  type RoundOutcome,
  type StateDelta,
  type TableState,
} from "@epsilon-reviewer/protocol/result";
import { isTileCode } from "@epsilon-reviewer/protocol/tiles";
import { ReviewFormatError } from "./formatError.ts";
import type {
  DecisionStep,
  EventStep,
  ReplayModel,
  ReplayRound,
  ReplayStep,
} from "./types.ts";

// 解析結果の文書を先頭から 1 回だけ読んで中身を確かめ、各手順に牌譜の位置と局面の番号を付ける。局面はここでは作らない。
// 席の数（4 人か 3 人）は、牌譜にある名前の数で決まる。席の番号と局面の席の数が、その数に合うかも確かめる。

const decisionFields = {
  seat: true,
  cause: true,
  resolve: true,
  candidates: true,
  chosen: true,
} satisfies Record<keyof WireDecision, true>;

interface Lengths {
  readonly players: { hand: number; river: number; melds: number }[];
  dora: number;
}

const EVENTS: ReadonlySet<string> = new Set(EVENT_KINDS);
const MELD_SIZES: Readonly<Record<Meld["type"], number>> = {
  CHI: 3,
  PON: 3,
  DAIMINKAN: 4,
  ANKAN: 4,
  KAKAN: 4,
};

/**
 * 解析結果の文書を確かめて、再生用のモデルに直す。
 *
 * @throws ReviewFormatError 解析結果の文書として読めないとき
 */
export function decodeResult(value: unknown): ReplayModel {
  const document = object(value);
  if (document.format !== RESULT_FORMAT) fail("Unsupported result format.");
  const temperature =
    document.temperature === undefined
      ? undefined
      : positive(document.temperature);
  const rounds = array(document.rounds);
  if (rounds.length === 0) fail("The result has no rounds.");
  const record = recordSummary(document.record);
  const seats = record.names.length;
  return {
    resultId: text(document.resultId),
    createdAt: text(document.createdAt),
    model: modelInfo(document.model),
    record,
    temperature,
    rounds: rounds.map((round, index) =>
      decodeRound(round, index, temperature !== undefined, seats),
    ),
  };
}

function decodeRound(
  value: unknown,
  index: number,
  valued: boolean,
  seats: number,
): ReplayRound {
  const round = object(value);
  const firstEvent = count(round.firstEvent);
  const start = tableState(round.start, seats);
  const lengths: Lengths = {
    players: start.players.map((player) => ({
      hand: player.hand.length,
      river: player.river.length,
      melds: player.melds.length,
    })),
    dora: start.dora.length,
  };
  const source = array(round.steps);
  if (source.length === 0) fail("A round has no steps.");
  const steps: ReplayStep[] = [];
  const deltas: StateDelta[] = [];
  let events = 0;
  let position = 0;
  try {
    for (; position < source.length; position++) {
      const step = object(source[position]);
      if (step.event !== undefined) {
        if (step.delta !== undefined)
          deltas.push(stateDelta(step.delta, lengths, seats));
        steps.push(
          eventStep(step, position, firstEvent + events, deltas.length, seats),
        );
        events++;
      } else {
        if (events === 0) fail("A round must start with an event.");
        steps.push(
          decisionStep(
            step,
            position,
            firstEvent,
            firstEvent + events - 1,
            deltas.length,
            valued,
            seats,
          ),
        );
      }
    }
  } catch (error) {
    if (error instanceof ReviewFormatError)
      fail(`rounds[${index}].steps[${position}]: ${error.message}`);
    throw error;
  }
  return {
    index,
    roundIndex: count(round.roundIndex),
    honba: count(round.honba),
    dealer: seat(round.dealer, seats),
    seats,
    start,
    deltas,
    steps,
  };
}

function eventStep(
  step: Fields,
  index: number,
  eventIndex: number,
  frame: number,
  seats: number,
): EventStep {
  if (step.seat !== undefined)
    fail("A step cannot be both an event and a decision.");
  const eventType = eventKind(step.event);
  const outcome =
    step.outcome === undefined ? null : roundOutcome(step.outcome, seats);
  const settles = eventType === "hora" || eventType === "ryukyoku";
  if (settles ? outcome?.type !== eventType : outcome !== null)
    fail("Only hora and ryukyoku events carry their own outcome.");
  const actor = step.actor === undefined ? -1 : seat(step.actor, seats);
  // イベントの種類と結果の組み合わせは、上で確かめてある。
  return {
    index,
    decision: false,
    eventIndex,
    eventType,
    actor,
    frame,
    outcome,
  } as EventStep;
}

function decisionStep(
  step: Fields,
  index: number,
  firstEvent: number,
  lastEvent: number,
  frame: number,
  valued: boolean,
  seats: number,
): DecisionStep {
  for (const field of Object.keys(step)) {
    if (!Object.hasOwn(decisionFields, field))
      fail("Unexpected decision field: " + field);
  }
  const actor = seat(step.seat, seats);
  const cause = step.cause === undefined ? lastEvent : count(step.cause);
  if (cause < firstEvent || cause > lastEvent)
    fail("A decision cause must be an earlier event of its round.");
  const resolve = step.resolve === undefined ? cause + 1 : count(step.resolve);
  candidateSet(step, valued);
  return {
    index,
    decision: true,
    eventIndex: resolve,
    causeEventIndex: cause,
    actor,
    frame,
    set: step as unknown as CandidateSet,
  };
}

function candidateSet(set: Fields, valued: boolean): void {
  if (!Array.isArray(set.candidates))
    fail("A decision must have a candidates array.");
  const rows = set.candidates;
  if (rows.length === 0) fail("A decision has no candidates.");
  for (const row of rows) candidateRow(row, valued);
  if (set.chosen !== undefined && count(set.chosen) >= rows.length)
    fail("The chosen candidate is out of range.");
}

function candidateRow(value: unknown, valued: boolean): void {
  const row = array(value);
  const actionId = count(row[0]);
  if (actionId > MAXIMUM_ACTION_ID) fail("A candidate has an invalid action.");
  if (valued) loss(row[1]);
  else unit(row[1]);
  const call = CALL_TYPES.has(actionOf(actionId).type);
  if (row.length !== (call ? 3 : 2))
    fail("Only call candidates carry their tiles.");
  if (call && tileList(row[2]).length === 0)
    fail("A call candidate has no tiles.");
}

function tableState(value: unknown, seats: number): TableState {
  const table = object(value);
  const players = array(table.players);
  if (players.length !== seats)
    fail("A table must have a player for every seat.");
  for (const player of players) playerState(player, seats);
  tileList(table.dora);
  count(table.honba);
  count(table.kyotaku);
  count(table.remaining);
  seat(table.activeSeat, seats);
  return value as TableState;
}

function playerState(value: unknown, seats: number): void {
  const player = object(value);
  integer(player.score);
  boolean(player.riichi);
  tileList(player.hand);
  if (player.draw !== null) tile(player.draw);
  for (const discard of array(player.river)) riverTile(discard);
  for (const entry of array(player.melds)) meld(entry, seats);
  nuki(player.nuki);
}

function stateDelta(
  value: unknown,
  lengths: Lengths,
  seats: number,
): StateDelta {
  const delta = object(value);
  if (delta.players !== undefined) {
    let previous = -1;
    for (const entry of array(delta.players)) {
      const change = object(entry);
      const at = seat(change.seat, seats);
      if (at <= previous)
        fail("Player changes must follow the seat order once each.");
      previous = at;
      if (change.score !== undefined) integer(change.score);
      if (change.riichi !== undefined) boolean(change.riichi);
      if (change.draw !== undefined && change.draw !== null) tile(change.draw);
      const length = lengths.players[at]!;
      if (change.hand !== undefined)
        length.hand = splice(change.hand, length.hand, tile);
      if (change.river !== undefined)
        length.river = splice(change.river, length.river, riverTile);
      if (change.melds !== undefined)
        length.melds = splice(change.melds, length.melds, (entry) =>
          meld(entry, seats),
        );
      if (change.nuki !== undefined) nuki(change.nuki);
    }
  }
  if (delta.dora !== undefined)
    lengths.dora = splice(delta.dora, lengths.dora, tile);
  if (delta.honba !== undefined) count(delta.honba);
  if (delta.kyotaku !== undefined) count(delta.kyotaku);
  if (delta.remaining !== undefined) count(delta.remaining);
  if (delta.activeSeat !== undefined) seat(delta.activeSeat, seats);
  return value as StateDelta;
}

/** 差し替える範囲が前の配列の中に収まるかを確かめ、差し替えた後の配列の長さを返す。 */
function splice(
  value: unknown,
  length: number,
  item: (value: unknown) => unknown,
): number {
  const change = array(value);
  const start = count(change[0]);
  const removeCount = count(change[1]);
  if (start + removeCount > length)
    fail("A splice is outside the previous array.");
  for (let position = 2; position < change.length; position++)
    item(change[position]);
  return length - removeCount + change.length - 2;
}

function riverTile(value: unknown): RiverTile {
  const discard = object(value);
  tile(discard.tile);
  for (const mark of [discard.tsumogiri, discard.riichi, discard.called])
    if (mark !== undefined && mark !== true)
      fail("A river mark is written only when true.");
  return value as RiverTile;
}

function meld(value: unknown, seats: number): Meld {
  const entry = object(value);
  const type = entry.type;
  if (typeof type !== "string" || !Object.hasOwn(MELD_SIZES, type))
    fail("Unsupported meld.");
  const size = MELD_SIZES[type as Meld["type"]];
  if (tileList(entry.tiles).length !== size) fail("Invalid meld tile count.");
  const from = integer(entry.from);
  const called = integer(entry.calledIndex);
  const added = integer(entry.addedIndex);
  if (
    type === "ANKAN"
      ? from !== -1 || called !== -1
      : from < 0 || from >= seats || called < 0 || called >= size
  )
    fail("Invalid called tile of a meld.");
  if (
    type === "KAKAN"
      ? added < 0 || added >= size || added === called
      : added !== -1
  )
    fail("Invalid added tile of a meld.");
  return value as Meld;
}

/** 抜いた北の数（0..4）。 */
function nuki(value: unknown): void {
  if (count(value) > 4) fail("A seat sets aside at most four norths.");
}

function roundOutcome(value: unknown, seats: number): RoundOutcome {
  const outcome = object(value);
  if (outcome.type === "ryukyoku") return value as RoundOutcome;
  if (outcome.type !== "hora") fail("Unsupported round outcome.");
  seat(outcome.actor, seats);
  seat(outcome.target, seats);
  tile(outcome.winningTile);
  if (outcome.details !== undefined) {
    const details = object(outcome.details);
    if (details.han !== undefined) count(details.han);
    if (details.fu !== undefined) count(details.fu);
    if (details.points !== undefined) count(details.points);
    if (details.yakuman !== undefined) count(details.yakuman);
    if (details.yaku !== undefined)
      for (const entry of array(details.yaku)) {
        const yaku = object(entry);
        text(yaku.code);
        count(yaku.han);
        count(yaku.yakuman);
      }
    if (details.uraIndicators !== undefined) tileList(details.uraIndicators);
  }
  return value as RoundOutcome;
}

function modelInfo(value: unknown): ResultModel {
  const model = object(value);
  text(model.modelId);
  text(model.revision);
  text(model.displayName);
  text(model.version);
  if (model.reward !== undefined && !isRankReward(model.reward))
    fail("model.reward must name a unit, a positive scale and the ranks.");
  return value as ResultModel;
}

function recordSummary(value: unknown): RecordSummary {
  const record = object(value);
  text(record.source);
  const names = array(record.names);
  if (names.length !== 3 && names.length !== 4)
    fail("The record must name three or four players.");
  for (const name of names) text(name);
  if (
    !Array.isArray(record.finalScores) ||
    record.finalScores.length !== names.length
  )
    fail("record.finalScores must contain a final score for every seat.");
  for (const score of record.finalScores) integer(score);
  count(record.roundCount);
  return value as RecordSummary;
}

function eventKind(value: unknown): EventKind {
  if (typeof value !== "string" || !EVENTS.has(value))
    fail("Unsupported event.");
  return value as EventKind;
}

function tileList(value: unknown): readonly unknown[] {
  const tiles = array(value);
  for (const entry of tiles) tile(entry);
  return tiles;
}

function tile(value: unknown): string {
  if (!isTileCode(value)) fail(`Invalid tile code: ${String(value)}.`);
  return value;
}

function seat(value: unknown, seats: number): number {
  if (
    !Number.isSafeInteger(value) ||
    (value as number) < 0 ||
    (value as number) >= seats
  )
    fail(`A seat must be 0 to ${seats - 1}.`);
  return value as number;
}

/** 0 以上の整数（個数・配列の位置・行動 ID）であることを確かめて返す。 */
function count(value: unknown): number {
  if (!Number.isSafeInteger(value) || (value as number) < 0)
    fail("A count or position must be a non-negative integer.");
  return value as number;
}

function integer(value: unknown): number {
  if (!Number.isSafeInteger(value)) fail("A value must be an integer.");
  return value as number;
}

function unit(value: unknown): void {
  if (typeof value !== "number" || !(value >= 0 && value <= 1))
    fail("A probability must be between 0 and 1.");
}

function loss(value: unknown): void {
  if (typeof value !== "number" || !(value >= 0 && value < Infinity))
    fail("A value loss must be a finite non-negative number.");
}

function positive(value: unknown): number {
  if (typeof value !== "number" || !(value > 0 && value < Infinity))
    fail("The temperature must be a positive number.");
  return value;
}

function boolean(value: unknown): void {
  if (typeof value !== "boolean") fail("A flag must be true or false.");
}

function text(value: unknown): string {
  if (typeof value !== "string") fail("A text field must be a string.");
  return value;
}

function object(value: unknown): Fields {
  if (!isFields(value)) fail("Expected an object.");
  return value;
}

function array(value: unknown): readonly unknown[] {
  if (!Array.isArray(value)) fail("Expected an array.");
  return value;
}

function fail(message: string): never {
  throw new ReviewFormatError(message);
}
