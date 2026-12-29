import type { Meld, WinDetails } from "@epsilon-reviewer/protocol/result";
import type { CSSProperties } from "react";
import { actionMessageKeys } from "../../language/actionMessages";
import { useLanguage } from "../../language/useLanguage";
import { yakuLabel } from "../../language/yakuMessages";
import { Tile } from "../../ui/Tile";
import { meldFace } from "../../ui/tileAssets.ts";
import { limitName, winMethod } from "../document/outcome.ts";
import type { WinOutcome } from "../document/types.ts";
import { useReplay } from "../ReplayContext.ts";
import { usePlayerName } from "../usePlayerName.ts";
import { SeatWind } from "./RoundResult";

/** 牌と牌の間隔と、手牌・和了牌・副露のまとまりどうしの間隔（牌の幅を 1 とした比）。 */
const TILE_GAP = 0.025;
const GROUP_GAP = 0.35;

/** 副露 1 つの幅（牌の幅を 1 とした比）。加槓で足した牌は鳴いた牌の上に重ねるので、幅に数えない。 */
function meldUnits({ type, tiles, calledIndex }: Meld): number {
  const count = type === "KAKAN" ? tiles.length - 1 : tiles.length;
  const sideways = calledIndex >= 0 ? 1 / 3 : 0;
  return count + sideways + (count - 1) * TILE_GAP;
}

/**
 * 手の列の幅を CSS へ渡す。手は、広い所では 1 列（row）に並べ、狭い所では副露を次の列に送る（wrap は長い方の列）。
 * 牌の幅は、この幅が欄に収まるように CSS が決める。
 */
function rowStyle(hand: readonly string[], melds: readonly Meld[]) {
  const closed = hand.length + 1 + (hand.length - 1) * TILE_GAP + GROUP_GAP;
  const open = melds.reduce(
    (units, meld, index) => units + (index && GROUP_GAP) + meldUnits(meld),
    0,
  );
  return {
    "--em-result-row-units": open === 0 ? closed : closed + GROUP_GAP + open,
    "--em-result-wrap-units": Math.max(closed, open),
    "--em-result-tile-gap-units": TILE_GAP,
    "--em-result-group-gap-units": GROUP_GAP,
  } as CSSProperties;
}

/** 和了 1 つの欄。和了した席と和了の種類、和了の大きさ、手、役、ドラの表示牌と抜いた北を出す。 */
export function WinningHand({ win }: { win: WinOutcome }) {
  const { t } = useLanguage();
  const nameOf = usePlayerName();
  const { table } = useReplay().playback;
  const { hand, melds, nuki } = table.players[win.actor]!;
  return (
    <article className="em-win" style={rowStyle(hand, melds)}>
      <header className="em-win-who">
        <SeatWind seat={win.actor} />
        <h2>{nameOf(win.actor)}</h2>
        <p>
          {winMethod(win) === "ron"
            ? t("outcome.ronFrom", { name: nameOf(win.target) })
            : t("outcome.tsumo")}
        </p>
      </header>
      <WinningValue details={win.details} />
      <div
        className="em-result-hand"
        role="group"
        aria-label={t("outcome.winningHand")}
        data-stacked={melds.some(({ type }) => type === "KAKAN")}
      >
        <div className="em-result-closed">
          <div className="em-result-concealed">
            {hand.map((tile, index) => (
              <Tile key={index} tile={tile} />
            ))}
          </div>
          <div className="em-result-winning-tile">
            <Tile tile={win.winningTile} />
            <span>{t("outcome.winningTile")}</span>
          </div>
        </div>
        {melds.length > 0 && (
          <div
            className="em-result-melds"
            role="group"
            aria-label={t("outcome.melds")}
          >
            {melds
              .map((meld, index) => <WinningMeld key={index} meld={meld} />)
              .reverse()}
          </div>
        )}
      </div>
      <WinningYaku yaku={win.details.yaku} />
      <div className="em-win-indicators">
        <WinningTiles label={t("outcome.doraIndicators")} tiles={table.dora} />
        <WinningTiles
          label={t("outcome.uraIndicators")}
          tiles={win.details.uraIndicators ?? []}
        />
        <WinningTiles
          label={t("outcome.nuki")}
          tiles={Array<string>(nuki).fill("N")}
        />
      </div>
    </article>
  );
}

function WinningMeld({ meld }: { meld: Meld }) {
  const { t } = useLanguage();
  const added = meld.type === "KAKAN" ? meld.addedIndex : null;
  return (
    <div
      className="em-result-meld"
      role="group"
      aria-label={t(actionMessageKeys[meld.type])}
    >
      {meld.tiles.map((_, index) => {
        if (index === added) return null;
        const sideways = index === meld.calledIndex;
        return (
          <span
            className="em-result-meld-tile"
            data-sideways={sideways}
            key={index}
          >
            <Tile tile={meldFace(meld, index)} />
            {sideways && added !== null && (
              <span className="em-result-added-tile">
                <Tile tile={meld.tiles[added]!} />
              </span>
            )}
          </span>
        );
      })}
    </div>
  );
}

/** 役満の倍数の呼び方。 */
function useYakumanName(): (count: number) => string {
  const { t } = useLanguage();
  return (count) =>
    t(count === 1 ? "outcome.yakuman" : "outcome.multipleYakuman", { count });
}

/** 和了の大きさ。満貫以上の呼び名（役満なら役満）、点数、翻と符を出す。 */
function WinningValue({ details }: { details: WinDetails }) {
  const { t, language } = useLanguage();
  const yakumanName = useYakumanName();
  const { han, fu, points, yakuman } = details;
  const limit = limitName(details);
  const hanText = t("outcome.han", { count: han });
  return (
    <p className="em-win-value">
      {(yakuman > 0 || limit) && (
        <strong className="em-win-limit">
          {limit ? t(`outcome.limit.${limit}`) : yakumanName(yakuman)}
        </strong>
      )}
      <span className="em-win-points">
        {points.toLocaleString(language)}
        <small>{t("outcome.points")}</small>
      </span>
      {yakuman === 0 && (
        <span className="em-win-hanfu">
          {fu === undefined
            ? hanText
            : t("outcome.hanFu", {
                han: hanText,
                fu: t("outcome.fu", { count: fu }),
              })}
        </span>
      )}
    </p>
  );
}

/** 役とドラの一覧。 */
function WinningYaku({ yaku }: Pick<WinDetails, "yaku">) {
  const { t } = useLanguage();
  const yakumanName = useYakumanName();
  return (
    <dl className="em-win-yaku" aria-label={t("outcome.yaku")}>
      {yaku.map(({ code, han, yakuman }, index) => (
        <div key={index} data-bonus={code.endsWith("DORA")}>
          <dt>{yakuLabel(code, t)}</dt>
          <dd>
            {yakuman > 0
              ? yakumanName(yakuman)
              : t("outcome.han", { count: han })}
          </dd>
        </div>
      ))}
    </dl>
  );
}

/** 名前の付いた牌のまとまり。牌が無ければ何も出さない。 */
function WinningTiles({
  label,
  tiles,
}: {
  label: string;
  tiles: readonly string[];
}) {
  if (tiles.length === 0) return null;
  return (
    <div className="em-win-indicator" role="group" aria-label={label}>
      <span aria-hidden="true">{label}</span>
      <div>
        {tiles.map((tile, index) => (
          <Tile key={index} tile={tile} />
        ))}
      </div>
    </div>
  );
}
