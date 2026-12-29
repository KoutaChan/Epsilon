import type { EventKind } from "@epsilon-reviewer/protocol/result";
import type { MessageKey } from "../../language/catalog.ts";
import { actionKey } from "../../language/format.ts";
import { BACK } from "../../ui/tileAssets.ts";
import type { Position, Round, WinOutcome } from "./types.ts";

/** イベントを 1 行で伝える内容。 */
export interface EventLine {
  /** 動いた席。席の無いイベントでは -1。 */
  readonly seat: number;
  readonly action: MessageKey;
  readonly tiles: readonly string[];
}

/** 牌を添えないイベントの文言。 */
const PLAIN_EVENTS = {
  start_kyoku: "event.start_kyoku",
  end_kyoku: "event.end_kyoku",
  end_game: "event.end_game",
  reach: "event.reach",
  reach_accepted: "event.reach_accepted",
  ryukyoku: "event.ryukyoku",
} as const satisfies Partial<Record<EventKind, MessageKey>>;

/** @param sees その席の手牌が見えているか。見えない席のツモ牌は裏向きにする */
export function describeEvent(
  round: Round,
  { event, outcomes }: Position,
  sees: (seat: number) => boolean,
): EventLine {
  const { kind, seat, frame } = event;
  const table = round.tables[frame]!;
  const player = table.players[seat]!;
  const line = (
    action: MessageKey,
    tiles: readonly string[] = [],
  ): EventLine => ({ seat, action, tiles });
  switch (kind) {
    case "hora": {
      const { actor, target, winningTile } = outcomes[0] as WinOutcome;
      return line(
        actor === target ? "action.TSUMO_AGARI" : "action.RON_AGARI",
        [winningTile],
      );
    }
    case "tsumo":
      return line("replay.draw", [sees(seat) ? player.draw! : BACK]);
    case "dahai": {
      const { tile, riichi, tsumogiri } = player.river.at(-1)!;
      return line(
        actionKey(riichi ? "RIICHI_DAHAI" : "DAHAI", tsumogiri ?? false),
        [tile],
      );
    }
    case "chi":
    case "pon":
    case "daiminkan":
    case "ankan": {
      const { type, tiles } = player.melds.at(-1)!;
      return line(`action.${type}`, tiles);
    }
    case "kakan": {
      const before = round.tables[frame - 1]!.players[seat]!.melds;
      const added = player.melds.find(
        ({ type }, index) =>
          type === "KAKAN" && before[index]?.type !== "KAKAN",
      )!;
      return line("action.KAKAN", added.tiles);
    }
    case "kita":
      return line("action.NUKI", ["N"]);
    case "dora":
      return line("event.dora", [table.dora.at(-1)!]);
    default:
      return line(PLAIN_EVENTS[kind]);
  }
}
