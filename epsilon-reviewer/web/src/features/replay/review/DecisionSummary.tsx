import { useMemo } from "react";
import { useLanguage } from "../../../language/LanguageProvider";
import { summarizePlayerDecisions } from "../model/decisionStats.ts";
import type { Playback } from "../playback/usePlayback.ts";
import { useDecisionRate } from "./useDecisionRate.ts";
import { useLossFormat } from "./useLossFormat.ts";

/**
 * 見ている席の、この局と対局全体の AI 一致率・悪手率・平均損失の表。判定は設定のメニューの解析の指標と同じ。
 * 価値を推定しないモデルでは平均損失の列を出さない。平均損失は、モデルが学んだ報酬の単位で出す。
 */
export function DecisionSummary({
  playback,
}: {
  playback: Pick<Playback, "model" | "roundIndex" | "seat">;
}) {
  const { t, locale } = useLanguage();
  const { model, roundIndex, seat } = playback;
  const whole = useMemo(() => summarizePlayerDecisions(model), [model]);
  const round = useMemo(
    () => summarizePlayerDecisions(model, roundIndex),
    [model, roundIndex],
  );
  const rate = useDecisionRate();
  const formatLoss = useLossFormat(model.model.reward);
  const valued = model.temperature !== undefined;
  const rows = [
    { key: "round", label: t("replay.roundStats"), stats: round[seat]! },
    { key: "match", label: t("replay.matchStats"), stats: whole[seat]! },
  ];
  return (
    <table className="em-decision-summary">
      <thead>
        <tr>
          <th scope="col">
            <span className="em-sr-only">{t("replay.statistics")}</span>
          </th>
          <th scope="col">{t("replay.agreementRate")}</th>
          <th scope="col">{t("replay.badMoveRate")}</th>
          {valued && <th scope="col">{t("replay.meanLoss")}</th>}
        </tr>
      </thead>
      <tbody>
        {rows.map(({ key, label, stats }) => (
          <tr key={key}>
            <th scope="row">
              {label}
              <small>
                {t("replay.decisionCount", {
                  count: stats.reviewed.toLocaleString(locale),
                })}
              </small>
            </th>
            <td>{rate(stats, stats.matched)}</td>
            <td>{rate(stats, stats.badMoves)}</td>
            {valued && (
              <td>
                {stats.meanLoss === null
                  ? t("replay.noValue")
                  : formatLoss(stats.meanLoss)}
              </td>
            )}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
