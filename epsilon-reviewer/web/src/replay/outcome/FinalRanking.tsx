import { useLanguage } from "../../language/useLanguage";
import { ranking } from "../document/outcome.ts";
import { useReplay } from "../ReplayContext.ts";
import { usePlayerName } from "../usePlayerName.ts";

/** 対局の最終の順位と持ち点。 */
export function FinalRanking() {
  const { t, language } = useLanguage();
  const nameOf = usePlayerName();
  const { game, seat: viewer } = useReplay().playback;
  return (
    <ol className="em-final-ranking" aria-label={t("outcome.finalScores")}>
      {ranking(game.finalScores).map((seat, index) => {
        const rank = index + 1;
        return (
          <li key={seat} data-rank={rank} data-perspective={seat === viewer}>
            <span
              className="em-final-rank"
              aria-label={t("outcome.rank", { rank })}
            >
              {rank}
            </span>
            <span className="em-final-name">
              {nameOf(seat)}
              {seat === viewer && <small>{t("outcome.perspective")}</small>}
            </span>
            <strong>
              {game.finalScores[seat]!.toLocaleString(language)}
              <small>{t("outcome.points")}</small>
            </strong>
          </li>
        );
      })}
    </ol>
  );
}
