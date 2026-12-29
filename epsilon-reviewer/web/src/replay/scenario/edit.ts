import type {
  PlayerState,
  RiverTile,
  TableState,
} from "@epsilon-reviewer/protocol/result";
import type { ScenarioEdits } from "@epsilon-reviewer/protocol/scenario";
import { tileOrder } from "@epsilon-reviewer/protocol/tiles";

// もしもの変更は、変えた後の局面で持つ。元の局面は書き換えず、変わらない席と配列は元の物をそのまま使う。変えた所の一覧と
// サーバへの要求は、元の局面との違いから作る。

export interface RiverSpot {
  readonly kind: "river";
  readonly seat: number;
  /** 河の中の位置（鳴かれた牌も数える）。 */
  readonly index: number;
}

/** 牌を選び直せる所。席は絶対の席。 */
export type TileSpot =
  | RiverSpot
  | { readonly kind: "dora"; readonly index: number }
  /** 判断する席の手牌。index は判断の局面での並びの中の位置で、手牌の枚数ならツモ牌。 */
  | { readonly kind: "hand"; readonly seat: number; readonly index: number };

/** 数を増減できる所。点数、抜いた北、本場、供託。 */
export type NumberSpot =
  | { readonly kind: "score" | "nuki"; readonly seat: number }
  | { readonly kind: "honba" | "kyotaku" };

export type Spot = TileSpot | NumberSpot;

/** 所を見分ける文字列。編集の吹き出しは、これを書いた data-scenario-key を目印に位置を合わせる。 */
export function spotKey(spot: Spot): string {
  const seat = "seat" in spot ? [spot.seat] : [];
  const index = "index" in spot ? [spot.index] : [];
  return [spot.kind, ...seat, ...index].join(":");
}

export function isTileSpot(spot: Spot): spot is TileSpot {
  return "index" in spot;
}

/** 手牌にツモ牌を続けた並び。 */
export function handTiles({ hand, draw }: PlayerState): readonly string[] {
  return draw === null ? hand : [...hand, draw];
}

export function riverTile(
  { players }: TableState,
  { seat, index }: RiverSpot,
): RiverTile {
  return players[seat]!.river[index]!;
}

export function tileAt(table: TableState, spot: TileSpot): string {
  switch (spot.kind) {
    case "river":
      return riverTile(table, spot).tile;
    case "dora":
      return table.dora[spot.index]!;
    case "hand":
      return handTiles(table.players[spot.seat]!)[spot.index]!;
  }
}

export function numberAt(table: TableState, spot: NumberSpot): number {
  return "seat" in spot
    ? table.players[spot.seat]![spot.kind]
    : table[spot.kind];
}

function withPlayer(
  table: TableState,
  seat: number,
  change: Partial<PlayerState>,
): TableState {
  return {
    ...table,
    players: table.players.map((player, other) =>
      other === seat ? { ...player, ...change } : player,
    ),
  };
}

function replaced<T>(items: readonly T[], index: number, item: T): T[] {
  return items.map((old, other) => (other === index ? item : old));
}

export function withRiverTile(
  table: TableState,
  { seat, index }: RiverSpot,
  tile: RiverTile,
): TableState {
  const { river } = table.players[seat]!;
  return withPlayer(table, seat, { river: replaced(river, index, tile) });
}

export function withTile(
  table: TableState,
  spot: TileSpot,
  tile: string,
): TableState {
  switch (spot.kind) {
    case "river":
      return withRiverTile(table, spot, { ...riverTile(table, spot), tile });
    case "dora":
      return { ...table, dora: replaced(table.dora, spot.index, tile) };
    case "hand": {
      const { hand } = table.players[spot.seat]!;
      return withPlayer(
        table,
        spot.seat,
        spot.index === hand.length
          ? { draw: tile }
          : { hand: replaced(hand, spot.index, tile) },
      );
    }
  }
}

export function withNumber(
  table: TableState,
  spot: NumberSpot,
  value: number,
): TableState {
  if (!("seat" in spot)) return { ...table, [spot.kind]: value };
  const next = withPlayer(table, spot.seat, { [spot.kind]: value });
  // 北を 1 枚抜くごとに補充のツモを 1 枚引くので、山の残りも同じだけ減る。
  return spot.kind === "nuki"
    ? { ...next, remaining: table.remaining + numberAt(table, spot) - value }
    : next;
}

/** spot を元の局面の値に戻す。 */
export function restore(
  table: TableState,
  original: TableState,
  spot: Spot,
): TableState {
  if (spot.kind === "river")
    return withRiverTile(table, spot, riverTile(original, spot));
  return isTileSpot(spot)
    ? withTile(table, spot, tileAt(original, spot))
    : withNumber(table, spot, numberAt(original, spot));
}

/** 元の局面と違う所を、河・手牌・点数・北（席の順）、ドラ、本場、供託の順に並べる。 */
export function changedSpots(
  original: TableState,
  table: TableState,
): readonly Spot[] {
  const spots: Spot[] = [];
  original.players.forEach((before, seat) => {
    const after = table.players[seat]!;
    if (after === before) return;
    before.river.forEach((tile, index) => {
      const other = after.river[index]!;
      if (tile.tile !== other.tile || !tile.tsumogiri !== !other.tsumogiri)
        spots.push({ kind: "river", seat, index });
    });
    const tiles = handTiles(after);
    handTiles(before).forEach((tile, index) => {
      if (tile !== tiles[index]) spots.push({ kind: "hand", seat, index });
    });
    for (const kind of ["score", "nuki"] as const)
      if (before[kind] !== after[kind]) spots.push({ kind, seat });
  });
  original.dora.forEach((tile, index) => {
    if (tile !== table.dora[index]) spots.push({ kind: "dora", index });
  });
  for (const kind of ["honba", "kyotaku"] as const)
    if (original[kind] !== table[kind]) spots.push({ kind });
  return spots;
}

/** 変更を、サーバへの要求の形にする。変えていない種類は書かない。 */
export function scenarioEdits(
  original: TableState,
  table: TableState,
): ScenarioEdits {
  const spots = changedSpots(original, table);
  const of = <K extends Spot["kind"]>(kind: K) =>
    spots.filter(
      (spot): spot is Extract<Spot, { kind: K }> => spot.kind === kind,
    );
  const rivers = of("river").map((spot) => {
    const { tile, tsumogiri = false } = riverTile(table, spot);
    return { seat: spot.seat, index: spot.index, tile, tsumogiri };
  });
  const placed = (kind: "dora" | "hand") =>
    of(kind).map((spot) => ({ index: spot.index, tile: tileAt(table, spot) }));
  const dora = placed("dora");
  const hand = placed("hand");
  const changed = (kind: NumberSpot["kind"]) =>
    spots.some((spot) => spot.kind === kind);
  return {
    ...(rivers.length > 0 && { rivers }),
    ...(dora.length > 0 && { dora }),
    ...(hand.length > 0 && { hand }),
    ...(changed("score") && { scores: table.players.map((it) => it.score) }),
    ...(changed("honba") && { honba: table.honba }),
    ...(changed("kyotaku") && { kyotaku: table.kyotaku }),
    ...(changed("nuki") && { nuki: table.players.map((it) => it.nuki) }),
  };
}

/** 手牌を牌の並び順に並べ直した局面。 */
export interface ArrangedTable {
  readonly table: TableState;
  /** 並べ直した手牌の位置ごとの、元の位置。 */
  readonly origins: readonly number[];
}

export function arrangeHand(table: TableState, seat: number): ArrangedTable {
  const { hand } = table.players[seat]!;
  // 並べ替えは安定なので、同じ牌は元の位置の順のまま。
  const origins = hand
    .map((_, index) => index)
    .sort((a, b) => tileOrder(hand[a]!) - tileOrder(hand[b]!));
  if (origins.every((origin, index) => origin === index))
    return { table, origins };
  return {
    table: withPlayer(table, seat, { hand: origins.map((at) => hand[at]!) }),
    origins,
  };
}
