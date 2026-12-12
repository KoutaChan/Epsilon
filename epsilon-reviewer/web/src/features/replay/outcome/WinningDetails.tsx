import type { WinDetails } from "@epsilon-reviewer/protocol/result";
import { Tile } from "../../../components/Tile";
import { useLanguage } from "../../../language/LanguageProvider";
import { yakuLabel } from "../../../language/yakuMessages";
import { limitName } from "../model/outcomeSummary.ts";

function useYakumanLabel() {
  const { t } = useLanguage();
  return (count: number) =>
    t(count === 1 ? "outcome.yakuman" : "outcome.multipleYakuman", { count });
}

/** 和了の大きさ。満貫以上の呼び名（役満なら役満）、点数、翻と符を出す。採点の内訳が無い和了では何も出さない。 */
export function WinningValue({ details }: { details: WinDetails | null }) {
  const { t, locale } = useLanguage();
  const yakumanLabel = useYakumanLabel();
  if (!details) return null;
  const limit = limitName(details);
  const han =
    details.han !== undefined ? t("outcome.han", { count: details.han }) : null;
  const fu =
    details.fu !== undefined ? t("outcome.fu", { count: details.fu }) : null;
  const hanFu = details.yakuman
    ? null
    : han && fu
      ? t("outcome.hanFu", { han, fu })
      : (han ?? fu);
  return (
    <p className="em-win-value">
      {(details.yakuman || limit) && (
        <strong className="em-win-limit">
          {details.yakuman
            ? yakumanLabel(details.yakuman)
            : t(`outcome.limit.${limit!}`)}
        </strong>
      )}
      {details.points !== undefined && (
        <span className="em-win-points">
          {details.points.toLocaleString(locale)}
          <small>{t("outcome.points")}</small>
        </span>
      )}
      {hanFu && <span className="em-win-hanfu">{hanFu}</span>}
    </p>
  );
}

/** 役とドラの一覧。 */
export function WinningYaku({ details }: { details: WinDetails | null }) {
  const { t } = useLanguage();
  const yakumanLabel = useYakumanLabel();
  if (!details?.yaku || details.yaku.length === 0) return null;
  return (
    <dl className="em-win-yaku" aria-label={t("outcome.yaku")}>
      {details.yaku.map((yaku, index) => (
        <div
          key={`${yaku.code}-${index}`}
          data-bonus={yaku.code.endsWith("DORA")}
        >
          <dt>{yakuLabel(yaku.code, t)}</dt>
          <dd>
            {yaku.yakuman > 0
              ? yakumanLabel(yaku.yakuman)
              : t("outcome.han", { count: yaku.han })}
          </dd>
        </div>
      ))}
    </dl>
  );
}

/** ドラ・裏ドラの表示牌と、三人打ちで抜いた北を、名前の付いたまとまりで並べる。 */
export function WinningIndicators({
  details,
  dora,
  nuki,
}: {
  details: WinDetails | null;
  dora: readonly string[];
  nuki: number;
}) {
  const { t } = useLanguage();
  const groups: { key: string; label: string; tiles: readonly string[] }[] = [
    { key: "dora", label: t("outcome.doraIndicators"), tiles: dora },
  ];
  if (details?.uraIndicators && details.uraIndicators.length > 0)
    groups.push({
      key: "ura",
      label: t("outcome.uraIndicators"),
      tiles: details.uraIndicators,
    });
  if (nuki > 0)
    groups.push({
      key: "nuki",
      label: t("outcome.nuki"),
      tiles: Array.from({ length: nuki }, () => "N"),
    });
  return (
    <div className="em-win-indicators">
      {groups.map((group) => (
        <div
          className="em-win-indicator"
          role="group"
          aria-label={group.label}
          key={group.key}
        >
          <span aria-hidden="true">{group.label}</span>
          <div>
            {group.tiles.map((tile, index) => (
              <Tile key={index} tile={tile} />
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}
