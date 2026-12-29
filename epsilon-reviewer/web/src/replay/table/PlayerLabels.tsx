import { seatName, windName } from "../../language/format";
import { useLanguage } from "../../language/useLanguage";
import {
  displaySeats,
  SEAT_SLOTS,
  seatAt,
  seatOffset,
} from "../document/seats.ts";
import type { Snapshot } from "../document/types.ts";
import { usePlayerNames } from "../names/usePlayerNames.ts";
import type { Playback } from "../playback/usePlayback.ts";
import type { TableElements } from "./tableElements.ts";

/**
 * 4 つの席の名札。自風・名前と、立直した席には「リーチ」を出す。置き場所は卓の描画が決める。
 *
 * @param snapshot 卓に描いている局面
 */
export function PlayerLabels({
  elements,
  playback,
  snapshot,
}: {
  elements: TableElements;
  playback: Pick<Playback, "round" | "seat">;
  snapshot: Snapshot;
}) {
  const { t, language } = useLanguage();
  const names = usePlayerNames();
  const { round, seat } = playback;
  return displaySeats(round.seats).map((offset, position) => {
    const slot = SEAT_SLOTS[position]!;
    // 三人打ちの空いた席にも、名札の要素は空のまま置いておく。卓の描画が 4 つの席の要素を受け取るため。
    if (offset === null)
      return (
        <div
          key={slot}
          ref={elements.labels[slot]}
          className="em-player-label"
          data-player-label={slot}
          hidden
        />
      );
    const player = snapshot.players[seatAt(seat, offset, round.seats)]!,
      name = names.name(player.name, player.seat),
      wind = windName(
        seatOffset(round.dealer, player.seat, round.seats),
        t,
        true,
      );
    return (
      <div
        key={slot}
        ref={elements.labels[slot]}
        className="em-player-label"
        data-player-label={slot}
        data-active={player.seat === snapshot.activeSeat}
        title={t("replay.playerTitle", {
          seat: seatName(player.seat, round, t),
          name,
          score: player.score.toLocaleString(language),
        })}
      >
        <span className="em-player-wind">{wind}</span>
        <span className="em-player-name">{name}</span>
        {/*
          立直は名札の上（対面と自家は名札の左）に「リーチ」と書き、名札の幅を変えない。名札は局面ごとに置き直さないため。
          立直していない席にも見えない文字を置き、卓の描画が文字の幅を測れるようにする。
        */}
        <span
          className="em-player-riichi"
          data-shown={player.riichi || undefined}
          aria-hidden={!player.riichi || undefined}
        >
          {t("mahjong.riichi")}
        </span>
      </div>
    );
  });
}
