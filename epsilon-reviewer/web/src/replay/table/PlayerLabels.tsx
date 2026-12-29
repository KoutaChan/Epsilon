import { seatName, windName } from "../../language/format";
import { useLanguage } from "../../language/useLanguage";
import { SEAT_SLOTS, slottedSeats, windIndex } from "../document/seats.ts";
import { useReplay } from "../ReplayContext.ts";
import { usePlayerName } from "../usePlayerName.ts";

/**
 * 4 つの席の名札。自風・名前と、立直した席には「リーチ」を出す。置き場所は卓の描画が決める。三人打ちの空いた席にも、
 * 描画が 4 つの席の要素を受け取れるように、隠した名札を置く。
 */
export function PlayerLabels() {
  const { t, language } = useLanguage();
  const nameOf = usePlayerName();
  const { playback, scenario, elements } = useReplay();
  const { round, seat: viewer } = playback;
  const { table } = scenario;
  const seated = slottedSeats(viewer, round.seats);
  return SEAT_SLOTS.map((slot) => {
    const label = {
      ref: elements.labels[slot],
      className: "em-player-label",
      "data-player-label": slot,
    };
    const seat = seated.find((entry) => entry.slot === slot)?.seat;
    if (seat === undefined) return <div key={slot} {...label} hidden />;
    const { score, riichi } = table.players[seat]!;
    return (
      <div
        key={slot}
        {...label}
        data-active={seat === table.activeSeat}
        title={t("replay.playerTitle", {
          seat: seatName(seat, round, t),
          name: nameOf(seat),
          score: score.toLocaleString(language),
        })}
      >
        <span className="em-player-wind">
          {windName(windIndex(seat, round.dealer, round.seats), t, true)}
        </span>
        <span className="em-player-name">{nameOf(seat)}</span>
        {/* 名札は局面ごとに置き直さないので、立直していない席にも見えない文字を置き、描画が文字の幅を測れるようにする。 */}
        <span
          className="em-player-riichi"
          data-shown={riichi || undefined}
          aria-hidden={!riichi || undefined}
        >
          {t("mahjong.riichi")}
        </span>
      </div>
    );
  });
}
