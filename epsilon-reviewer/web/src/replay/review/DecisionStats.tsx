import { useMemo } from "react";
import { useLanguage } from "../../language/useLanguage";
import { MISTAKE_LOSS } from "../document/decisionGrade.ts";
import { summarizePlayerDecisions } from "../document/decisionStats.ts";
import { usePlayerNames } from "../names/usePlayerNames.ts";
import type { Playback } from "../playback/usePlayback.ts";
import { useDecisionRate } from "./useDecisionRate.ts";
import { useLossFormat } from "./useLossFormat.ts";

/**
 * 見ている席の、対局全体の解析の指標。名前、判断の数、AI 一致率、悪手率を出す。価値を推定したモデルでは平均損失も
 * 出し、一致と悪手の説明を損失で数える文にする。損失と悪手のしきい値は、モデルが学んだ報酬の単位で出す。
 */
export function DecisionStats({
  playback,
}: {
  playback: Pick<Playback, "model" | "snapshot" | "seat">;
}) {
  const { t, language } = useLanguage();
  const names = usePlayerNames();
  const { model, snapshot, seat } = playback;
  const statistics = useMemo(() => summarizePlayerDecisions(model), [model]);
  const rate = useDecisionRate();
  const formatLoss = useLossFormat(model.model.reward);
  const stats = statistics[seat]!;
  const name = names.name(snapshot.players[seat]!.name, seat);
  const noDecisions =
    stats.reviewed === 0 ? t("replay.noDecisions") : undefined;
  const valued = stats.meanLoss !== null;
  return (
    <section className="em-decision-stats" aria-label={t("replay.statistics")}>
      <strong className="em-stats-player" title={name}>
        {name}
      </strong>
      <span className="em-stats-scope">
        {t("replay.statisticsScope", {
          count: stats.reviewed.toLocaleString(language),
        })}
      </span>
      <dl>
        <div
          title={t(
            valued
              ? "replay.valueAgreementDescription"
              : "replay.agreementDescription",
          )}
        >
          <dt>{t("replay.agreementRate")}</dt>
          <dd aria-label={noDecisions}>{rate(stats, stats.matched)}</dd>
        </div>
        <div
          title={
            valued
              ? t("replay.valueBadMoveDescription", {
                  threshold: formatLoss(MISTAKE_LOSS),
                })
              : t("replay.badMoveDescription")
          }
        >
          <dt>{t("replay.badMoveRate")}</dt>
          <dd aria-label={noDecisions}>{rate(stats, stats.badMoves)}</dd>
        </div>
        {stats.meanLoss !== null && (
          <div title={t("replay.meanLossDescription")}>
            <dt>{t("replay.meanLoss")}</dt>
            <dd>{formatLoss(stats.meanLoss)}</dd>
          </div>
        )}
      </dl>
    </section>
  );
}
