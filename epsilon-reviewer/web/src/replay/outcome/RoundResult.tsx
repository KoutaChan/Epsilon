import type { MessageKey } from "../../language/catalog";
import { seatName, seatWind } from "../../language/format.ts";
import { useLanguage } from "../../language/useLanguage";
import type { RoundSummary, SeatMark } from "../document/outcome.ts";
import { seatsFromDealer } from "../document/seats.ts";
import { useReplay } from "../ReplayContext.ts";
import { usePlayerName } from "../usePlayerName.ts";
import { WinningHand } from "./WinningHand";

/** 席の印の見た目の種類と、文言。 */
const MARKS = {
  tsumo: { kind: "win", label: "outcome.tsumo" },
  ron: { kind: "win", label: "outcome.ron" },
  nagashi: { kind: "win", label: "outcome.nagashiMangan" },
  dealIn: { kind: "deal-in", label: "outcome.dealIn" },
  tenpai: { kind: "tenpai", label: "outcome.tenpai" },
  noten: { kind: "noten", label: "outcome.noten" },
} as const satisfies Record<SeatMark, { kind: string; label: MessageKey }>;

/** 局の精算。和了ごとの手と、席ごとの点数の増減を並べる。 */
export function RoundResult({ summary }: { summary: RoundSummary }) {
  return (
    <div className="em-round-outcome">
      {summary.wins.length > 0 && (
        <div className="em-wins">
          {summary.wins.map((win) => (
            <WinningHand key={win.actor} win={win} />
          ))}
        </div>
      )}
      <Settlement seats={summary.seats} />
    </div>
  );
}

/** 席ごとの、局の点数の増減と、精算の後の持ち点・順位。東家から順に並べる。 */
function Settlement({ seats }: Pick<RoundSummary, "seats">) {
  const { t, language } = useLanguage();
  const nameOf = usePlayerName();
  const { round, table } = useReplay().playback;
  return (
    <section
      className="em-outcome-scores"
      aria-labelledby="outcome-scores-title"
    >
      <h2 id="outcome-scores-title" className="em-sr-only">
        {t("outcome.settlement")}
      </h2>
      <ol className="em-score-list">
        {seatsFromDealer(round.dealer, round.seats).map((seat) => {
          const { change, rank, mark } = seats[seat]!;
          const direction = change > 0 ? "gain" : change < 0 ? "loss" : "even";
          return (
            <li
              key={seat}
              data-change={direction}
              data-mark={mark ? MARKS[mark].kind : undefined}
            >
              <span className="em-score-who">
                <SeatWind seat={seat} />
                <span className="em-score-name">{nameOf(seat)}</span>
                {mark && (
                  <span className="em-score-mark">{t(MARKS[mark].label)}</span>
                )}
              </span>
              <span className="em-score-change">
                <span className="em-sr-only">{t("outcome.roundChange")}</span>
                {t(`outcome.${direction}`, {
                  points: Math.abs(change).toLocaleString(language),
                })}
              </span>
              <span className="em-score-total">
                <span className="em-sr-only">{t("outcome.score")}</span>
                {table.players[seat]!.score.toLocaleString(language)}
              </span>
              <span className="em-score-rank" data-rank={rank}>
                {t("outcome.rank", { rank })}
              </span>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

/** 席の自風を 1 文字で出す印。読み上げには席の名前（東家など）を使う。 */
export function SeatWind({ seat }: { seat: number }) {
  const { t } = useLanguage();
  const { round } = useReplay().playback;
  return (
    <span
      className="em-seat-wind"
      role="img"
      aria-label={seatName(seat, round, t)}
    >
      {seatWind(seat, round, t, true)}
    </span>
  );
}
