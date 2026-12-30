import type { TableState } from "@epsilon-reviewer/protocol/result";
import { TILE_ROWS, tileCopies } from "@epsilon-reviewer/protocol/tiles";
import type { GameEvent, Round } from "../document/types.ts";
import {
  handTiles,
  isTileSpot,
  numberAt,
  tileAt,
  type NumberSpot,
  type Spot,
  type TileSpot,
} from "./edit.ts";

/** もしもで変える判断と、その局面。 */
export interface ScenarioBase {
  readonly round: Round;
  /** 判断する席。 */
  readonly seat: number;
  readonly table: TableState;
  /** 判断のきっかけになったイベント。 */
  readonly trigger: GameEvent;
  /** この局で判断までにツモった席。 */
  readonly drawn: ReadonlySet<number>;
}

const SCORE_LIMIT = 200_000;
const STICK_LIMIT = 20;

/**
 * 判断する席から見える牌を、牌の記号ごとに数える（自分の手牌とツモ牌、全員の河・副露・抜いた北、ドラ表示牌）。数える
 * 範囲はサーバの検証と同じ。
 */
function countVisible(table: TableState, viewer: number): Map<string, number> {
  const counts = new Map<string, number>();
  const add = (tile: string, count = 1) =>
    counts.set(tile, (counts.get(tile) ?? 0) + count);
  for (const tile of handTiles(table.players[viewer]!)) add(tile);
  for (const { river, melds, nuki } of table.players) {
    // 鳴かれた牌は副露の側で数える。
    for (const { tile, called } of river) if (!called) add(tile);
    for (const { tiles } of melds) for (const tile of tiles) add(tile);
    add("N", nuki);
  }
  for (const tile of table.dora) add(tile);
  return counts;
}

export interface TileChoice {
  readonly tile: string;
  /** 変える所の牌を除いて、見えている同じ記号の牌の数。 */
  readonly visible: number;
  readonly current: boolean;
  /** 見えている牌が物理牌の数に達していて、ここには置けないか。今の牌は選び直せる。 */
  readonly full: boolean;
}

/** 変える所に置く牌の一覧。卓に無い牌（三人打ちの 2〜8 萬と赤の 5 萬）は並べない。 */
export function tileChoices(
  { seat }: ScenarioBase,
  table: TableState,
  spot: TileSpot,
): readonly (readonly TileChoice[])[] {
  const now = tileAt(table, spot);
  const counts = countVisible(table, seat);
  counts.set(now, counts.get(now)! - 1);
  return TILE_ROWS.map((row) =>
    row.flatMap((tile) => {
      const copies = tileCopies(tile, table.players.length);
      if (copies === 0) return [];
      const visible = counts.get(tile) ?? 0;
      const current = tile === now;
      return { tile, visible, current, full: !current && visible >= copies };
    }),
  );
}

export interface NumberRange {
  readonly min: number;
  readonly max: number;
}

export function numberRange(
  base: ScenarioBase,
  table: TableState,
  spot: NumberSpot,
): NumberRange {
  switch (spot.kind) {
    case "score":
      return { min: -SCORE_LIMIT, max: SCORE_LIMIT };
    case "honba":
      return { min: 0, max: STICK_LIMIT };
    // この局で判断までに出た立直棒の分より減らすと、局の始めの供託が負になる。
    case "kyotaku":
      return {
        min: base.table.kyotaku - base.round.tables[0]!.kyotaku,
        max: STICK_LIMIT,
      };
    case "nuki":
      return nukiRange(base, table, spot.seat);
  }
}

/** 北抜きの数をこれより増やせない理由と、減らせない理由（response）。 */
export type NukiReason = "noDraw" | "full" | "wall" | "reserved" | "response";

export interface NukiRange extends NumberRange {
  /** まだ見えていない北の数。 */
  readonly free: number;
  readonly reason: NukiReason | null;
}

const NORTHS = 4;

/**
 * 席の抜いた北の数の範囲。北を抜くには、その席のツモの番と、補充にツモる山の牌が要る。北抜きと加槓への応答では、この後
 * の補充のツモの 1 枚を山に残し、応答している北抜きそのものは無くせない。
 */
export function nukiRange(
  { seat: viewer, trigger, drawn }: ScenarioBase,
  table: TableState,
  seat: number,
): NukiRange {
  const { nuki } = table.players[seat]!;
  const free = Math.max(
    0,
    NORTHS - (countVisible(table, viewer).get("N") ?? 0),
  );
  const reserved = trigger.kind === "kita" || trigger.kind === "kakan" ? 1 : 0;
  const spare = Math.max(0, table.remaining - reserved);
  const min = trigger.kind === "kita" && trigger.seat === seat ? 1 : 0;
  const range = { min, max: nuki, free };
  if (!drawn.has(seat)) return { ...range, reason: "noDraw" };
  if (free === 0) return { ...range, reason: "full" };
  if (spare === 0)
    return { ...range, reason: table.remaining === 0 ? "wall" : "reserved" };
  return {
    ...range,
    max: nuki + Math.min(free, spare),
    reason: nuki <= min && min > 0 ? "response" : null,
  };
}

/** 変えた所を元に戻せるか。元の値が、今ここで選べる値のときだけ戻せる。 */
export function canRestore(
  base: ScenarioBase,
  table: TableState,
  spot: Spot,
): boolean {
  if (isTileSpot(spot)) {
    const original = tileAt(base.table, spot);
    return tileChoices(base, table, spot).some((row) =>
      row.some(({ tile, full }) => tile === original && !full),
    );
  }
  const original = numberAt(base.table, spot);
  const { min, max } = numberRange(base, table, spot);
  return min <= original && original <= max;
}

/**
 * 局面のその所を変えられるか。鳴かれた河の牌は、鳴いた席の副露と食い違うので変えない。手牌は、判断する席がまだ立直して
 * いないときだけ変えられる。
 */
export function canEdit(table: TableState, spot: TileSpot): boolean {
  if (spot.kind === "dora") return spot.index < table.dora.length;
  const player = table.players[spot.seat]!;
  if (spot.kind === "hand")
    return !player.riichi && spot.index < handTiles(player).length;
  const tile = player.river[spot.index];
  return tile !== undefined && !tile.called;
}
