import { useLanguage } from "../../language/LanguageProvider";
import {
  seatRanks,
  type DrawSummary,
  type WinningHand,
} from "../document/outcomeSummary.ts";
import type { ReplayRound, Snapshot } from "../document/types.ts";
import { SeatWind } from "./SeatWind";

/**
 * 局の点数の増減と、精算の後の持ち点・順位を、東家から順に並べる。和了した席・放銃した席・流局で聴牌していた席には印を
 * 付ける。
 */
export function RoundScores({
  round,
  snapshot,
  changes,
  winners,
  draw,
  name,
}: {
  round: ReplayRound;
  snapshot: Snapshot;
  changes: readonly number[];
  winners: readonly WinningHand[];
  draw: DrawSummary | null;
  name: (seat: number) => string;
}) {
  const { t, locale } = useLanguage();
  const number = (value: number) => value.toLocaleString(locale);
  const ranks = seatRanks(snapshot.players.map((player) => player.score));
  const mark = (seat: number): { kind: string; label: string } | null => {
    const winner = winners.find((entry) => entry.player.seat === seat);
    if (winner) return { kind: "win", label: t(`outcome.${winner.method}`) };
    if (
      winners.some((entry) => entry.method === "ron" && entry.target === seat)
    )
      return { kind: "deal-in", label: t("outcome.dealIn") };
    if (draw?.nagashi.includes(seat))
      return { kind: "win", label: t("outcome.nagashiMangan") };
    if (draw?.tenpai)
      return draw.tenpai[seat]
        ? { kind: "tenpai", label: t("outcome.tenpai") }
        : { kind: "noten", label: t("outcome.noten") };
    return null;
  };
  return (
    <section
      className="em-outcome-scores"
      aria-labelledby="outcome-scores-title"
    >
      <h2 id="outcome-scores-title">{t("outcome.settlement")}</h2>
      <ol className="em-score-list">
        {snapshot.players.map((_, offset) => {
          const seat = (round.dealer + offset) % round.seats;
          const change = changes[seat]!;
          const tag = mark(seat);
          return (
            <li
              key={seat}
              data-change={change > 0 ? "gain" : change < 0 ? "loss" : "even"}
              data-mark={tag?.kind}
            >
              <span className="em-score-who">
                <SeatWind seat={seat} round={round} />
                <span className="em-score-name">{name(seat)}</span>
                {tag && <span className="em-score-mark">{tag.label}</span>}
              </span>
              <span className="em-score-change">
                <span className="em-sr-only">{t("outcome.roundChange")}</span>
                {t(
                  change > 0
                    ? "outcome.gain"
                    : change < 0
                      ? "outcome.loss"
                      : "outcome.even",
                  { points: number(Math.abs(change)) },
                )}
              </span>
              <span className="em-score-total">
                <span className="em-sr-only">{t("outcome.score")}</span>
                {number(snapshot.players[seat]!.score)}
              </span>
              <span className="em-score-rank" data-rank={ranks[seat]}>
                {t("outcome.rank", { rank: ranks[seat]! })}
              </span>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
