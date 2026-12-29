import { useMemo } from "react";
import { useLanguage } from "../../language/useLanguage";
import {
  MISTAKE_LOSS,
  summarize,
  type JudgementSummary,
} from "../document/judgement.ts";
import { useReplay } from "../ReplayContext.ts";
import { usePlayerName } from "../usePlayerName.ts";
import { useLossFormat } from "./useLossFormat.ts";

/** 見ている席の判断の評価を、対局全体と今の局でまとめる。 */
function useSummaries() {
  const { judgements, seat, round } = useReplay().playback;
  return useMemo(() => {
    const own = judgements.filter((judgement) => judgement.seat === seat);
    return {
      match: summarize(own),
      round: summarize(own.filter((entry) => entry.round === round.index)),
    };
  }, [judgements, seat, round]);
}

interface Metric {
  readonly label: string;
  readonly description: string;
  value(summary: JudgementSummary): string;
}

/** 解析の指標。AI 一致率と悪手率。価値を推定したモデルでは平均損失も出し、損失で数える説明にする。 */
function useMetrics(): readonly Metric[] {
  const { t, language } = useLanguage();
  const { game } = useReplay().playback;
  const formatLoss = useLossFormat();
  const percent = new Intl.NumberFormat(language, {
    style: "percent",
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  });
  const rate = (count: number, { reviewed }: JudgementSummary) =>
    reviewed === 0 ? t("replay.noValue") : percent.format(count / reviewed);
  const agreement = {
    label: t("replay.agreementRate"),
    value: (summary: JudgementSummary) => rate(summary.matched, summary),
  };
  const badMoves = {
    label: t("replay.badMoveRate"),
    value: (summary: JudgementSummary) => rate(summary.badMoves, summary),
  };
  if (game.temperature === undefined)
    return [
      { ...agreement, description: t("replay.agreementDescription") },
      { ...badMoves, description: t("replay.badMoveDescription") },
    ];
  return [
    { ...agreement, description: t("replay.valueAgreementDescription") },
    {
      ...badMoves,
      description: t("replay.valueBadMoveDescription", {
        threshold: formatLoss(MISTAKE_LOSS),
      }),
    },
    {
      label: t("replay.meanLoss"),
      description: t("replay.meanLossDescription"),
      value: ({ meanLoss }) =>
        meanLoss === null ? t("replay.noValue") : formatLoss(meanLoss),
    },
  ];
}

/** 見ている席の、対局全体の指標。 */
export function MatchStatistics() {
  const { t, language } = useLanguage();
  const name = usePlayerName()(useReplay().playback.seat);
  const { match } = useSummaries();
  return (
    <section className="em-decision-stats" aria-label={t("replay.statistics")}>
      <strong className="em-stats-player" title={name}>
        {name}
      </strong>
      <span className="em-stats-scope">
        {t("replay.statisticsScope", {
          count: match.reviewed.toLocaleString(language),
        })}
      </span>
      <dl>
        {useMetrics().map(({ label, description, value }) => (
          <div key={label} title={description}>
            <dt>{label}</dt>
            <dd
              aria-label={
                match.reviewed === 0 ? t("replay.noDecisions") : undefined
              }
            >
              {value(match)}
            </dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

/** 見ている席の、この局と対局全体の指標の表。 */
export function StatisticsTable() {
  const { t, language } = useLanguage();
  const { match, round } = useSummaries();
  const metrics = useMetrics();
  return (
    <table className="em-decision-summary">
      <thead>
        <tr>
          <th scope="col">
            <span className="em-sr-only">{t("replay.statistics")}</span>
          </th>
          {metrics.map(({ label }) => (
            <th key={label} scope="col">
              {label}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {(
          [
            ["replay.roundStats", round],
            ["replay.matchStats", match],
          ] as const
        ).map(([label, summary]) => (
          <tr key={label}>
            <th scope="row">
              {t(label)}
              <small>
                {t("replay.decisionCount", {
                  count: summary.reviewed.toLocaleString(language),
                })}
              </small>
            </th>
            {metrics.map(({ label, value }) => (
              <td key={label}>{value(summary)}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
