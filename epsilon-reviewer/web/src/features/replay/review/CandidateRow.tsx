import { ChevronRight } from "lucide-react";
import type { KeyboardEvent } from "react";
import { Tile } from "../../../components/Tile";
import { actionMessage } from "../../../language/actionMessages";
import type { Translate } from "../../../language/catalog";
import { useLanguage } from "../../../language/LanguageProvider";
import { gradeLoss } from "../model/decisionGrade.ts";
import type { Candidate } from "../model/types.ts";
import type { OriginalCandidate } from "../scenario/scenario.ts";

/** 候補の行動の名前。 */
export const candidateAction = (candidate: Candidate, t: Translate) =>
  t(actionMessage(candidate.type, candidate.tsumogiri));

/** 百分率の数字（小数 1 桁、単位なし）。 */
const percent = (probability: number) => (probability * 100).toFixed(1);

/** 元の局面と比べた順位の動き。 */
type RankMove = "up" | "down" | "same";

const rankMove = (before: number, now: number): RankMove =>
  before > now ? "up" : before < now ? "down" : "same";

/**
 * 候補 1 つの行。行動の名前、牌、損失か選択率、実際の選択の印を出す。もしもの候補では、元の局面の値と順位の動きも
 * 添える。損失は局面ごとの最善手との差で、局面が違うとそのまま比べられないので、比べるのは順位の動きにする。
 */
export function CandidateRow({
  candidate,
  rank,
  detail,
  valued,
  formatLoss,
  outside,
  yielding,
  original,
  onCall,
}: {
  candidate: Candidate;
  /** 今の局面での順位（1 から）。 */
  rank: number;
  /** 一覧の行の形にするか。しなければ、卓に重ねる候補欄の形にする。 */
  detail: boolean;
  /** 価値を推定したモデルの候補か。そのときは損失を主に見せ、確率は推奨度として添える。 */
  valued: boolean;
  /** 損失を、モデルが学んだ報酬の単位の文字にする（符号なし）。 */
  formatLoss: (loss: number) => string;
  /** 上位に入らなかった実際の選択として、区切って出す行か。 */
  outside: boolean;
  /** 欄が収まらないときに、上位に入らなかった実際の選択へ場所を譲る行か。 */
  yielding: boolean;
  /** 元の局面の同じ行動の候補。元の局面と比べていなければ undefined、元の局面に無い行動なら null。 */
  original: OriginalCandidate | null | undefined;
  /** 行を押したときに、鳴いた後の打牌へ進む関数。進めない行では null。 */
  onCall: ((candidate: Candidate) => void) | null;
}) {
  const { t } = useLanguage();
  const action = candidateAction(candidate, t);
  const rate = percent(candidate.probability);
  const loss = candidate.valueLoss ?? 0;
  const grade = valued ? gradeLoss(loss) : null;
  const lossText = (value: number) =>
    gradeLoss(value) === "best"
      ? t("grade.best")
      : t("candidate.loss", { loss: formatLoss(value) });
  const description = grade
    ? t("candidate.valueDescription", {
        action,
        grade: t(`grade.${grade}`),
        loss: formatLoss(loss),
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
  const move = original ? rankMove(original.rank, rank) : null;
  const previousRate = original ? percent(original.previous.probability) : "";
  const comparison = original !== undefined && (
    <div className="em-scenario-compare">
      <span>
        {!original
          ? t("scenario.rankNew")
          : valued
            ? t("scenario.compare", {
                value: lossText(original.previous.valueLoss ?? 0),
                rate: previousRate,
              })
            : t("scenario.compareRate", { rate: previousRate })}
      </span>
      {original && move && (
        <span data-move={move}>
          {move === "same"
            ? t("scenario.rankSame")
            : t(move === "up" ? "scenario.rankUp" : "scenario.rankDown", {
                from: original.rank,
                to: rank,
              })}
        </span>
      )}
    </div>
  );
  const next = onCall ? t("scenario.callNext", { action }) : undefined;
  const label = candidate.chosen
    ? t("candidate.withChosen", {
        description,
        chosen: t("candidate.chosen"),
      })
    : description;
  return (
    <li
      className={`${detail ? "em-review-row em-review-action" : "em-action-row"}${rank === 1 ? " is-top" : ""}${outside ? " is-outside" : ""}${yielding ? " is-yielding" : ""}${onCall ? " is-callable" : ""}`}
      aria-label={next ? t("candidate.withNext", { label, next }) : label}
      {...(onCall && {
        role: "button",
        tabIndex: 0,
        title: next,
        onClick: () => onCall(candidate),
        onKeyDown: (event: KeyboardEvent) => {
          if (event.key !== "Enter" && event.key !== " ") return;
          event.preventDefault();
          onCall(candidate);
        },
      })}
    >
      {detail && <span className="em-review-rank">{rank}</span>}
      <div className="em-review-copy">
        <div className="em-choice-line">
          <span className="em-choice-name">
            {action}
            {onCall && (
              <ChevronRight className="em-scenario-next" aria-hidden="true" />
            )}
          </span>
          {!detail && (
            <span className={`em-choice-rate${gradeClass}`}>{figure}</span>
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
        {comparison}
      </div>
      {detail && (
        <span className={`em-review-value${gradeClass}`}>{figure}</span>
      )}
    </li>
  );
}
