import type {
  EventKind,
  EventStep,
  TableState,
} from "@epsilon-reviewer/protocol/result";
import type { MessageKey } from "../../language/catalog.ts";
import { actionKey } from "../../language/format.ts";
import { BACK } from "../../ui/tileAssets.ts";
import { fail } from "./shape.ts";
import type { GameEvent, WinOutcome } from "./types.ts";

/** 牌を添えないイベントの文言。 */
const PLAIN_EVENTS = {
  start_kyoku: "event.start_kyoku",
  end_kyoku: "event.end_kyoku",
  end_game: "event.end_game",
  reach: "event.reach",
  reach_accepted: "event.reach_accepted",
  ryukyoku: "event.ryukyoku",
} as const satisfies Partial<Record<EventKind, MessageKey>>;

/**
 * イベントを 1 行で伝える、行動の名前と牌を読み取る。
 *
 * @param before 直前の局面
 * @param after 直後の局面
 * @throws ReviewFormatError イベントで動いた牌が、局面に無い
 */
export function describeEvent(
  { event: kind, actor = -1, outcome }: EventStep,
  before: TableState,
  after: TableState,
): Pick<GameEvent, "action" | "tiles"> {
  const actorIn = (table: TableState) =>
    table.players[actor] ?? fail("must name the seat that acts");
  switch (kind) {
    case "hora": {
      const { actor, target, winningTile } = outcome as WinOutcome;
      return {
        action: actor === target ? "action.TSUMO_AGARI" : "action.RON_AGARI",
        tiles: [winningTile],
      };
    }
    case "tsumo":
      return {
        action: "replay.draw",
        tiles: [actorIn(after).draw ?? fail("must draw a tile")],
      };
    case "dahai": {
      const { tile, riichi, tsumogiri } =
        actorIn(after).river.at(-1) ?? fail("must discard a tile");
      return {
        action: actionKey(
          riichi ? "RIICHI_DAHAI" : "DAHAI",
          tsumogiri ?? false,
        ),
        tiles: [tile],
      };
    }
    case "chi":
    case "pon":
    case "daiminkan":
    case "ankan": {
      const { type, tiles } =
        actorIn(after).melds.at(-1) ?? fail("must make a meld");
      return { action: `action.${type}`, tiles };
    }
    case "kakan": {
      const { melds } = actorIn(before);
      const { tiles } =
        actorIn(after).melds.find(
          ({ type }, index) =>
            type === "KAKAN" && melds[index]?.type !== "KAKAN",
        ) ?? fail("must add a tile to a meld");
      return { action: "action.KAKAN", tiles };
    }
    case "kita":
      return { action: "action.NUKI", tiles: ["N"] };
    case "dora":
      return {
        action: "event.dora",
        tiles: [after.dora.at(-1) ?? fail("must turn a dora indicator")],
      };
    default:
      return { action: PLAIN_EVENTS[kind], tiles: [] };
  }
}

/**
 * イベントに添えて出す牌。手牌の見えない席がツモった牌は、裏向きにする。
 *
 * @param sees その席の手牌が見えているか
 */
export function shownTiles(
  { kind, seat, tiles }: GameEvent,
  sees: (seat: number) => boolean,
): readonly string[] {
  return kind === "tsumo" && !sees(seat) ? [BACK] : tiles;
}
