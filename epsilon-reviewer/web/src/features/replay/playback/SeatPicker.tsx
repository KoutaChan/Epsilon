import { Check, ChevronDown } from "lucide-react";
import { seatName } from "../../../language/format";
import { useLanguage } from "../../../language/LanguageProvider";
import { seatAt } from "../model/seats.ts";
import { usePlayerNames } from "../names/playerNames.tsx";
import type { TableElements } from "../table/tableElements.ts";
import type { Playback } from "./usePlayback.ts";
import type { PlaybackMenu } from "./usePlaybackMenu.ts";

/** 視点の席を選ぶメニュー。ボタンには今の視点の風を出し、一覧には親から順に風と名前を並べる。 */
export function SeatPicker({
  elements,
  playback,
  menu,
}: {
  elements: TableElements;
  playback: Playback;
  menu: PlaybackMenu;
}) {
  const { t } = useLanguage();
  const names = usePlayerNames();
  const { round, snapshot, seat, dispatch } = playback;
  return (
    <details className="em-seat-picker" open={menu.open === "seat"}>
      <summary
        ref={elements.control}
        className="em-seat-trigger"
        onClick={menu.toggle("seat")}
        aria-label={t("replay.chooseSeat", {
          seat: seatName(seat, round, t),
          name: names.name(snapshot.players[seat]!.name, seat),
        })}
      >
        <span className="em-seat-label">{seatName(seat, round, t)}</span>
        <ChevronDown />
      </summary>
      <div className="em-seat-menu">
        {snapshot.players.map((_, offset) => {
          const player =
            snapshot.players[seatAt(round.dealer, offset, round.seats)]!;
          return (
            <button
              key={player.seat}
              aria-pressed={player.seat === seat}
              onClick={() => {
                dispatch({ type: "seat", seat: player.seat });
                menu.close();
              }}
            >
              <span className="em-seat-option-wind">
                {seatName(player.seat, round, t)}
              </span>
              <span className="em-seat-option-name">
                {names.name(player.name, player.seat)}
              </span>
              {player.seat === seat && <Check />}
            </button>
          );
        })}
      </div>
    </details>
  );
}
