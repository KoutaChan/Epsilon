import type { Meld } from "@epsilon-reviewer/protocol/result";
import type { CSSProperties } from "react";
import { Tile } from "../../../components/Tile";
import { meldFace } from "../../../components/tileAssets.ts";
import { actionMessageKeys } from "../../../language/actionMessages";
import { useLanguage } from "../../../language/LanguageProvider";
import type { WinningHand } from "../model/outcomeSummary.ts";
import type { ReplayRound } from "../model/types.ts";
import { SeatWind } from "./SeatWind";
import { WinningIndicators, WinningValue, WinningYaku } from "./WinningDetails";

/** 牌と牌の間隔（牌の幅を 1 とした比）。 */
const RESULT_TILE_GAP = 0.025;
/** 手牌・和了牌・副露のまとまりどうしの間隔（牌の幅を 1 とした比）。 */
const RESULT_GROUP_GAP = 0.35;

/** 副露 1 つの幅（牌の幅を 1 とした比）。加槓で足した牌は鳴いた牌の上に重ねるので、幅に数えない。 */
function meldUnits(meld: Meld): number {
  const tileCount = meld.tiles.length - Number(meld.type === "KAKAN");
  return (
    tileCount +
    Number(meld.calledIndex >= 0) / 3 +
    (tileCount - 1) * RESULT_TILE_GAP
  );
}

/**
 * 和了 1 つの欄。和了した席と和了の種類、和了の大きさ、手、役、ドラの表示牌と抜いた北を出す。
 * 手は、広い所では 1 列に並べ、狭い所では副露を次の列に送る。牌の幅は、列の幅（牌の幅を 1 とした比。1 列のときと、
 * 副露を送ったとき）から CSS が決める。
 */
export function WinningHandArticle({
  winner,
  round,
  dora,
  name,
}: {
  winner: WinningHand;
  round: ReplayRound;
  dora: readonly string[];
  name: (seat: number) => string;
}) {
  const { t } = useLanguage();
  const {
    hand,
    winningTile,
    details,
    player: { seat, melds, nuki },
  } = winner;
  const closedUnits =
    hand.length + 1 + (hand.length - 1) * RESULT_TILE_GAP + RESULT_GROUP_GAP;
  const meldsUnits =
    melds.reduce((units, meld) => units + meldUnits(meld), 0) +
    Math.max(0, melds.length - 1) * RESULT_GROUP_GAP;
  const style = {
    "--em-result-row-units":
      closedUnits + (melds.length > 0 ? RESULT_GROUP_GAP + meldsUnits : 0),
    "--em-result-wrap-units": Math.max(closedUnits, meldsUnits),
    "--em-result-tile-gap-units": RESULT_TILE_GAP,
    "--em-result-group-gap-units": RESULT_GROUP_GAP,
  } as CSSProperties;
  return (
    <article className="em-win" style={style}>
      <header className="em-win-who">
        <SeatWind seat={seat} round={round} />
        <h2>{name(seat)}</h2>
        <p>
          {winner.method === "ron"
            ? t("outcome.ronFrom", { name: name(winner.target) })
            : t("outcome.tsumo")}
        </p>
      </header>
      <WinningValue details={details} />
      <div
        className="em-result-hand"
        role="group"
        aria-label={t("outcome.winningHand")}
        data-stacked={melds.some((meld) => meld.type === "KAKAN")}
      >
        <div className="em-result-closed">
          <div className="em-result-concealed">
            {hand.map((tile, index) => (
              <Tile key={index} tile={tile} />
            ))}
          </div>
          <div className="em-result-winning-tile">
            <Tile tile={winningTile} />
            <span>{t("outcome.winningTile")}</span>
          </div>
        </div>
        {melds.length > 0 && (
          <div
            className="em-result-melds"
            role="group"
            aria-label={t("outcome.melds")}
          >
            {melds.map((_, index) => {
              const meldIndex = melds.length - 1 - index;
              return <WinningMeld key={meldIndex} meld={melds[meldIndex]!} />;
            })}
          </div>
        )}
      </div>
      <WinningYaku details={details} />
      <WinningIndicators details={details} dora={dora} nuki={nuki} />
    </article>
  );
}

function WinningMeld({ meld }: { meld: Meld }) {
  const { t } = useLanguage();
  return (
    <div
      className="em-result-meld"
      role="group"
      aria-label={t(actionMessageKeys[meld.type])}
    >
      {meld.tiles.map((_, index) => {
        if (meld.type === "KAKAN" && index === meld.addedIndex) return null;
        const sideways = index === meld.calledIndex;
        return (
          <span
            className="em-result-meld-tile"
            data-sideways={sideways}
            key={index}
          >
            <Tile tile={meldFace(meld, index)} />
            {sideways && meld.type === "KAKAN" && (
              <span className="em-result-added-tile">
                <Tile tile={meld.tiles[meld.addedIndex]!} />
              </span>
            )}
          </span>
        );
      })}
    </div>
  );
}
