import { useLanguage } from "../../language/useLanguage";
import { topCandidates } from "../document/candidates.ts";
import { useReplay } from "../ReplayContext.ts";
import { ScenarioEditor } from "../scenario/ScenarioEditor";
import { ScenarioToggle } from "../scenario/ScenarioToggle";
import { ScenarioWarnings } from "../scenario/ScenarioWarnings";
import { CandidateRow, useActionName } from "./CandidateRow";

/**
 * 今の判断の候補の一覧。見出しの左に、もしもを始める・終えるボタンを置く。もしもの候補を出しているときは、元の局面の
 * 候補と比べて順位の動きを出し、鳴いた後の打牌を見ている間は、その鳴きを見出しに出して、鳴く前へ戻れるようにする。
 * Sidebar では全部の候補を、ほかでは上位と実際の選択を並べる。縦の画面では、もしもの編集の欄を候補の代わりに出す。
 */
export function CandidateList() {
  const { t } = useLanguage();
  const { playback, scenario, screen } = useReplay();
  const actionName = useActionName();
  const { candidates, comparison, branch, editing } = scenario;
  const afterCall = branch?.done ? branch.call : null;
  const all = screen.style === "sidebar";
  const { top, outside, yielding } = all
    ? { top: candidates, outside: null, yielding: null }
    : topCandidates(candidates, comparison !== null);
  const previous =
    comparison &&
    new Map(
      comparison.map((candidate, index) => [
        candidate.actionId,
        { candidate, rank: index + 1 },
      ]),
    );
  const rows = outside ? [...top, outside] : top;
  return (
    <>
      <div className="em-action-heading">
        <ScenarioToggle />
        <span className="em-action-title">
          {t(
            playback.game.temperature === undefined
              ? "candidate.heading"
              : "candidate.valueHeading",
          )}
          {(comparison || afterCall) && (
            <span className="em-scenario-chip">
              {afterCall
                ? t("scenario.afterCall", { action: actionName(afterCall) })
                : t("scenario.chip")}
            </span>
          )}
        </span>
        {afterCall ? (
          <button className="em-scenario-back" onClick={branch!.leave}>
            {t("common.back")}
          </button>
        ) : (
          !all &&
          rows.length > 0 && (
            <small>
              <span className="em-action-count">
                {t("candidate.top", { count: top.length })}
              </span>
              {/* 3 番目の候補が実際の選択に場所を譲っている間の件数。 */}
              {yielding && (
                <span className="em-action-count is-yielded">
                  {t("candidate.top", { count: top.length - 1 })}
                </span>
              )}
            </small>
          )
        )}
      </div>
      <ScenarioWarnings />
      {screen.layout === "portrait" && editing?.selection ? (
        <ScenarioEditor />
      ) : rows.length > 0 ? (
        <ol
          className={
            all || screen.layout === "portrait"
              ? "em-review-list"
              : "em-action-list"
          }
        >
          {rows.map((candidate) => (
            <CandidateRow
              key={candidate.actionId}
              candidate={candidate}
              rank={candidates.indexOf(candidate) + 1}
              outside={candidate === outside}
              yielding={candidate === yielding}
              previous={
                previous
                  ? (previous.get(candidate.actionId) ?? null)
                  : undefined
              }
            />
          ))}
        </ol>
      ) : (
        all && <p className="em-review-empty">{t("replay.noCandidates")}</p>
      )}
    </>
  );
}
