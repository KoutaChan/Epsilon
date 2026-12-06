import type { KeyboardEvent } from "react";
import { ChevronRight } from "lucide-react";
import { Tile } from "../../components/Tile";
import { actionMessage } from "../../language/actionMessages";
import { useLanguage } from "../../language/LanguageProvider";
import { listedCandidates } from "./model/candidates.ts";
import { gradeLoss, hasValueLoss } from "./model/decisionGrade.ts";
import type { Candidate } from "./model/types.ts";
import { compareCandidates, isCall } from "./scenario/scenario.ts";

/**
 * 候補の一覧。元の局面の候補（comparison）を渡すと、もしもの候補と比べて順位の動きを出す。onCall を渡すと、チー・ポンの行を押して鳴いた後の打牌へ進める。
 * 選んだチー・ポン（afterCall）は見出しに出し、鳴く前の候補へ戻れるようにする。all では上位 3 件に絞らず全部の候補を出す。
 */
export function CandidateList({
  candidates,
  comparison = null,
  detail = false,
  all = false,
  onCall = null,
  afterCall = null,
  onLeave,
}: {
  candidates: readonly Candidate[];
  comparison?: readonly Candidate[] | null;
  detail?: boolean;
  all?: boolean;
  onCall?: ((candidate: Candidate) => void) | null;
  afterCall?: Candidate | null;
  onLeave?: () => void;
}) {
  const { t } = useLanguage();
  const valued = hasValueLoss(candidates);
  const compared = comparison && compareCandidates(comparison, candidates);
  const { top, outside } = listedCandidates(candidates, compared !== null, all);
  const rows = outside ? [...top, outside] : top;
  const actionName = (candidate: Candidate) =>
    t(actionMessage(candidate.type, candidate.tsumogiri));
  const lossText = (loss: number) =>
    gradeLoss(loss) === "best"
      ? t("grade.best")
      : t("candidate.loss", { loss: loss.toFixed(3) });
  return (
    <>
      <div className="em-action-heading">
        <span className="em-action-title">
          {t(valued ? "candidate.valueHeading" : "candidate.heading")}
          {(compared || afterCall) && (
            <span className="em-scenario-chip">
              {afterCall
                ? t("scenario.afterCall", { action: actionName(afterCall) })
                : t("scenario.chip")}
            </span>
          )}
        </span>
        {afterCall && onLeave ? (
          <button className="em-scenario-back" onClick={onLeave}>
            {t("common.back")}
          </button>
        ) : (
          <small>
            {t(all ? "candidate.all" : "candidate.top", { count: top.length })}
          </small>
        )}
      </div>
      <ol className={detail ? "em-review-list" : "em-action-list"}>
        {rows.map((candidate) => {
          const rank = candidates.indexOf(candidate) + 1;
          const action = actionName(candidate);
          const rate = (candidate.probability * 100).toFixed(1);
          // 価値を推定したモデルでは損失を主に見せ、確率は推奨度として添える。
          const loss = candidate.valueLoss ?? 0;
          const grade = valued ? gradeLoss(loss) : null;
          const description = grade
            ? t("candidate.valueDescription", {
                action,
                grade: t(`grade.${grade}`),
                loss: loss.toFixed(3),
                rate,
              })
            : t("candidate.description", { action, rate });
          const figure = grade ? (
            <>
              {lossText(loss)}
              <small className="em-choice-preference">
                {t("candidate.preference", { rate })}
              </small>
            </>
          ) : (
            <>
              {rate}
              <small>{t("candidate.rateUnit")}</small>
            </>
          );
          const gradeClass = grade ? ` em-grade-${grade}` : "";
          const chosen = candidate.chosen && (
            <span className="em-choice-tail">{t("candidate.chosen")}</span>
          );
          // 横の一覧では、牌のある候補の「実際の選択」を牌と損失の下の段へ分けて置き、候補欄の幅を抑える。牌の無い見送りや和了では、牌の位置に置く。
          const below = !detail && candidate.tiles.length > 0;
          // 損失は局面ごとの最善手との差で、局面が違うとそのまま比べられない。元の局面の値は添えるだけにして、順位の動きで比べる。
          const entry = compared && (compared.get(candidate) ?? null);
          const move = !entry
            ? null
            : entry.rank > rank
              ? "up"
              : entry.rank < rank
                ? "down"
                : "same";
          const previousRate = entry
            ? (entry.previous.probability * 100).toFixed(1)
            : "";
          const comparisonLine = compared && (
            <div className="em-scenario-compare">
              <span>
                {!entry
                  ? t("scenario.rankNew")
                  : valued
                    ? t("scenario.compare", {
                        value: lossText(entry.previous.valueLoss ?? 0),
                        rate: previousRate,
                      })
                    : t("scenario.compareRate", { rate: previousRate })}
              </span>
              {entry && move && (
                <span data-move={move}>
                  {move === "same"
                    ? t("scenario.rankSame")
                    : t(
                        move === "up" ? "scenario.rankUp" : "scenario.rankDown",
                        {
                          from: entry.rank,
                          to: rank,
                        },
                      )}
                </span>
              )}
            </div>
          );
          // もしもの間は、チー・ポンの行を押すと鳴いた後の打牌を見られる。
          const call = isCall(candidate) ? onCall : null;
          const next = call ? t("scenario.callNext", { action }) : undefined;
          const label = candidate.chosen
            ? t("candidate.withChosen", {
                description,
                chosen: t("candidate.chosen"),
              })
            : description;
          return (
            <li
              key={candidate.actionId}
              className={`${detail ? "em-review-row em-review-action" : "em-action-row"}${rank === 1 ? " is-top" : ""}${candidate === outside ? " is-outside" : ""}${call ? " is-callable" : ""}`}
              aria-label={
                next ? t("candidate.withNext", { label, next }) : label
              }
              {...(call && {
                role: "button",
                tabIndex: 0,
                title: next,
                onClick: () => call(candidate),
                onKeyDown: (event: KeyboardEvent) => {
                  if (event.key !== "Enter" && event.key !== " ") return;
                  event.preventDefault();
                  call(candidate);
                },
              })}
            >
              {detail && <span className="em-review-rank">{rank}</span>}
              <div className="em-review-copy">
                <div className="em-choice-line">
                  <span className="em-choice-name">
                    {action}
                    {call && (
                      <ChevronRight
                        className="em-scenario-next"
                        aria-hidden="true"
                      />
                    )}
                  </span>
                  {!detail && (
                    <span className={`em-choice-rate${gradeClass}`}>
                      {figure}
                    </span>
                  )}
                </div>
                {(candidate.tiles.length > 0 || chosen) && (
                  <div className="em-choice-tiles">
                    {candidate.tiles.map((tile, tileIndex) => (
                      <Tile tile={tile} key={tileIndex} />
                    ))}
                    {!below && chosen}
                  </div>
                )}
                {below && chosen}
                {comparisonLine}
              </div>
              {detail && (
                <span className={`em-review-value${gradeClass}`}>{figure}</span>
              )}
            </li>
          );
        })}
      </ol>
    </>
  );
}
