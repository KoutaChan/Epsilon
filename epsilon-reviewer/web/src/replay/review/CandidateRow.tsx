import { ChevronRight } from "lucide-react";
import { actionMessage } from "../../language/actionMessages";
import { useLanguage } from "../../language/useLanguage";
import { pressable } from "../../ui/pressable.ts";
import { Tile } from "../../ui/Tile";
import type { Candidate } from "../document/candidates.ts";
import { gradeLoss } from "../document/judgement.ts";
import { useReplay } from "../ReplayContext.ts";
import { useLossFormat } from "./useLossFormat.ts";

/** 候補の行動の名前を返す関数。 */
export function useActionName(): (candidate: Candidate) => string {
  const { t } = useLanguage();
  return ({ type, tsumogiri }) => t(actionMessage(type, tsumogiri));
}

/** 元の局面での、同じ行動の候補とその順位（1 から）。 */
interface PreviousCandidate {
  readonly candidate: Candidate;
  readonly rank: number;
}

/** 百分率の数字（小数 1 桁、単位なし）。 */
const percent = ({ probability }: Candidate) => (probability * 100).toFixed(1);

/** 損失を短い文にする関数。損失の無い手は「最善」と書く。 */
function useLossText(): (loss: number) => string {
  const { t } = useLanguage();
  const formatLoss = useLossFormat();
  return (loss) =>
    gradeLoss(loss) === "best"
      ? t("grade.best")
      : t("candidate.loss", { loss: formatLoss(loss) });
}

/**
 * 候補 1 つの行。行動の名前、牌、損失か選択率、実際の選択の印を出す。価値を推定したモデルでは損失を主に見せ、選択率は
 * 推奨度として添える。もしもの間は、チー・ポンの行を押すと鳴いた後の打牌へ進む。
 *
 * @param rank 今の局面での順位（1 から）
 * @param outside 上位に入らなかった実際の選択として、区切って出す行か
 * @param yielding 欄が収まらないときに、上位に入らなかった実際の選択へ場所を譲る行か
 * @param previous 元の局面での同じ行動の候補。元の局面と比べていなければ undefined、元の局面に無い行動なら null
 */
export function CandidateRow({
  candidate,
  rank,
  outside,
  yielding,
  previous,
}: {
  candidate: Candidate;
  rank: number;
  outside: boolean;
  yielding: boolean;
  previous: PreviousCandidate | null | undefined;
}) {
  const { t } = useLanguage();
  const { screen, scenario } = useReplay();
  const formatLoss = useLossFormat();
  const lossText = useLossText();
  const { type, tiles, loss, chosen } = candidate;
  const action = useActionName()(candidate);
  const rate = percent(candidate);
  const grade = loss === null ? null : gradeLoss(loss);
  const description = grade
    ? t("candidate.valueDescription", {
        action,
        grade: t(`grade.${grade}`),
        loss: formatLoss(loss!),
        rate,
      })
    : t("candidate.description", { action, rate });
  const label = chosen
    ? t("candidate.withChosen", {
        description,
        chosen: t("candidate.chosen"),
      })
    : description;
  // 大明槓の後は嶺上のツモが分からないので、鳴いた後の打牌へ進めるのはチーとポンだけ。
  const follow = type === "CHI" || type === "PON" ? scenario.branchTo : null;
  const next = t("scenario.callNext", { action });
  const overlay = screen.layout === "desktop" && screen.style === "modern";
  const figure = (
    <span
      className={`${overlay ? "em-choice-rate" : "em-review-value"}${grade ? ` em-grade-${grade}` : ""}`}
    >
      {grade ? lossText(loss!) : rate}
      <small className={grade ? "em-choice-preference" : undefined}>
        {grade ? t("candidate.preference", { rate }) : t("candidate.rateUnit")}
      </small>
    </span>
  );
  const chosenMark = chosen && (
    <span className="em-choice-tail">{t("candidate.chosen")}</span>
  );
  // 卓に重ねる欄では、牌のある候補の印を牌の下の段へ分け、欄の幅を抑える。
  const markBelow = overlay && tiles.length > 0;
  return (
    <li
      className={[
        overlay ? "em-action-row" : "em-review-row em-review-action",
        rank === 1 && "is-top",
        outside && "is-outside",
        yielding && "is-yielding",
        follow && "is-callable",
      ]
        .filter(Boolean)
        .join(" ")}
      aria-label={follow ? t("candidate.withNext", { label, next }) : label}
      {...(follow && {
        title: next,
        ...pressable(() => follow(candidate)),
      })}
    >
      {!overlay && <span className="em-review-rank">{rank}</span>}
      <div className="em-review-copy">
        <div className="em-choice-line">
          <span className="em-choice-name">
            {action}
            {follow && (
              <ChevronRight className="em-scenario-next" aria-hidden="true" />
            )}
          </span>
          {overlay && figure}
        </div>
        {(tiles.length > 0 || chosen) && (
          <div className="em-choice-tiles">
            {tiles.map((tile, index) => (
              <Tile tile={tile} key={index} />
            ))}
            {!markBelow && chosenMark}
          </div>
        )}
        {markBelow && chosenMark}
        {previous !== undefined && (
          <Comparison previous={previous} rank={rank} />
        )}
      </div>
      {!overlay && figure}
    </li>
  );
}

/**
 * 元の局面での値と、順位の動き。損失は局面ごとの最善手との差で、局面が違うとそのまま比べられないので、動きは順位で
 * 出す。
 */
function Comparison({
  previous,
  rank,
}: {
  previous: PreviousCandidate | null;
  rank: number;
}) {
  const { t } = useLanguage();
  const lossText = useLossText();
  if (previous === null)
    return (
      <div className="em-scenario-compare">
        <span>{t("scenario.rankNew")}</span>
      </div>
    );
  const { candidate, rank: from } = previous;
  const rate = percent(candidate);
  const move = from > rank ? "up" : from < rank ? "down" : "same";
  return (
    <div className="em-scenario-compare">
      <span>
        {candidate.loss === null
          ? t("scenario.compareRate", { rate })
          : t("scenario.compare", { value: lossText(candidate.loss), rate })}
      </span>
      <span data-move={move}>
        {move === "same"
          ? t("scenario.rankSame")
          : t(move === "up" ? "scenario.rankUp" : "scenario.rankDown", {
              from,
              to: rank,
            })}
      </span>
    </div>
  );
}
