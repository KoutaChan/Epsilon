import type { ReactNode } from "react";
import { useLanguage } from "../../../language/LanguageProvider";
import { listedCandidates } from "../model/candidates.ts";
import type { Playback } from "../playback/usePlayback.ts";
import { compareCandidates, isCall } from "../scenario/scenario.ts";
import { ScenarioToggle } from "../scenario/ScenarioToggle";
import type { Scenario } from "../scenario/useScenario.ts";
import { candidateAction, CandidateRow } from "./CandidateRow";
import { useLossFormat } from "./useLossFormat.ts";

/**
 * 今の判断の候補の一覧。見出しの左に、もしもを始める・終えるボタンを置く。もしもの候補を出しているときは、元の局面の
 * 候補と比べて順位の動きを出す。応答の判断では、チー・ポンの行を押して鳴いた後の打牌へ進める。鳴いた後の打牌を
 * 見ている間は、そのチー・ポンを見出しに出し、鳴く前の候補へ戻れるようにする。
 */
export function CandidateList({
  scenario,
  playback,
  detail = false,
  all = false,
  children,
}: {
  scenario: Pick<
    Scenario,
    | "active"
    | "available"
    | "canStart"
    | "toggle"
    | "candidates"
    | "comparison"
    | "branch"
    | "branchTo"
    | "leaveBranch"
  >;
  playback: Pick<Playback, "model" | "round" | "seat">;
  /** 一覧の行の形にするか。しなければ、卓に重ねる候補欄の形にする。 */
  detail?: boolean;
  /** 上位 3 件に絞らず、全部の候補を出すか。 */
  all?: boolean;
  /** 見出しの下に、候補の行の代わりに出す中身。無ければ候補の行を出す。 */
  children?: ReactNode;
}) {
  const { t } = useLanguage();
  const { candidates, comparison } = scenario;
  const afterCall =
    scenario.branch?.status === "done" ? scenario.branch.call : null;
  // 見出しは候補の無い位置でも出すので、価値を推定したモデルかは解析結果から決める。
  const valued = playback.model.temperature !== undefined;
  const formatLoss = useLossFormat(playback.model.model.reward);
  const compared = comparison && compareCandidates(comparison, candidates);
  const { top, outside, yielding } = listedCandidates(
    candidates,
    compared !== null,
    all,
  );
  const rows = outside ? [...top, outside] : top;
  return (
    <>
      <div className="em-action-heading">
        <ScenarioToggle scenario={scenario} playback={playback} />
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
        {/* 全部の候補を出すときは件数を書かない。上位に絞るときだけ何件かを添える。3 番目の候補が実際の選択に
            場所を譲っている間は、譲った後の件数を出す。 */}
        {afterCall ? (
          <button className="em-scenario-back" onClick={scenario.leaveBranch}>
            {t("common.back")}
          </button>
        ) : (
          !all &&
          rows.length > 0 && (
            <small>
              <span className="em-action-count">
                {t("candidate.top", { count: top.length })}
              </span>
              {yielding && (
                <span className="em-action-count is-yielded">
                  {t("candidate.top", { count: top.length - 1 })}
                </span>
              )}
            </small>
          )
        )}
      </div>
      {children ??
        (rows.length > 0 && (
          <ol className={detail ? "em-review-list" : "em-action-list"}>
            {rows.map((candidate) => (
              <CandidateRow
                key={candidate.actionId}
                candidate={candidate}
                rank={candidates.indexOf(candidate) + 1}
                detail={detail}
                valued={valued}
                formatLoss={formatLoss}
                outside={candidate === outside}
                yielding={candidate === yielding}
                original={
                  compared ? (compared.get(candidate) ?? null) : undefined
                }
                // もしもの間は、チー・ポンの行を押すと鳴いた後の打牌を見られる。
                onCall={isCall(candidate) ? scenario.branchTo : null}
              />
            ))}
          </ol>
        ))}
    </>
  );
}
