import { useLanguage } from "../../../language/LanguageProvider";
import { listedCandidates } from "../model/candidates.ts";
import { hasValueLoss } from "../model/decisionGrade.ts";
import { compareCandidates, isCall } from "../scenario/scenario.ts";
import type { Scenario } from "../scenario/useScenario.ts";
import { candidateAction, CandidateRow } from "./CandidateRow";

/**
 * 今の判断の候補の一覧。もしもの候補を出しているときは、元の局面の候補と比べて順位の動きを出す。応答の判断では、
 * チー・ポンの行を押して鳴いた後の打牌へ進める。鳴いた後の打牌を見ている間は、そのチー・ポンを見出しに出し、
 * 鳴く前の候補へ戻れるようにする。
 */
export function CandidateList({
  scenario,
  detail = false,
  all = false,
}: {
  scenario: Pick<
    Scenario,
    "candidates" | "comparison" | "branch" | "branchTo" | "leaveBranch"
  >;
  /** 一覧の行の形にするか。しなければ、卓に重ねる候補欄の形にする。 */
  detail?: boolean;
  /** 上位 3 件に絞らず、全部の候補を出すか。 */
  all?: boolean;
}) {
  const { t } = useLanguage();
  const { candidates, comparison } = scenario;
  const afterCall =
    scenario.branch?.status === "done" ? scenario.branch.call : null;
  const valued = hasValueLoss(candidates);
  const compared = comparison && compareCandidates(comparison, candidates);
  const { top, outside } = listedCandidates(candidates, compared !== null, all);
  const rows = outside ? [...top, outside] : top;
  return (
    <>
      <div className="em-action-heading">
        <span className="em-action-title">
          {t(valued ? "candidate.valueHeading" : "candidate.heading")}
          {(compared || afterCall) && (
            <span className="em-scenario-chip">
              {afterCall
                ? t("scenario.afterCall", {
                    action: candidateAction(afterCall, t),
                  })
                : t("scenario.chip")}
            </span>
          )}
        </span>
        {afterCall ? (
          <button className="em-scenario-back" onClick={scenario.leaveBranch}>
            {t("common.back")}
          </button>
        ) : (
          <small>
            {t(all ? "candidate.all" : "candidate.top", { count: top.length })}
          </small>
        )}
      </div>
      <ol className={detail ? "em-review-list" : "em-action-list"}>
        {rows.map((candidate) => (
          <CandidateRow
            key={candidate.actionId}
            candidate={candidate}
            rank={candidates.indexOf(candidate) + 1}
            detail={detail}
            valued={valued}
            outside={candidate === outside}
            original={compared ? (compared.get(candidate) ?? null) : undefined}
            // もしもの間は、チー・ポンの行を押すと鳴いた後の打牌を見られる。
            onCall={isCall(candidate) ? scenario.branchTo : null}
          />
        ))}
      </ol>
    </>
  );
}
