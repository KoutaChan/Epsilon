import { tileName } from "../../../components/Tile";
import { useLanguage } from "../../../language/LanguageProvider";
import type { Snapshot } from "../model/types.ts";
import { usePlayerNames } from "../names/playerNames.tsx";
import type { Playback } from "../playback/usePlayback.ts";

/**
 * 卓の牌を文で出す（画面には出さず、読み上げに使う）。席ごとに、手牌・ツモ牌・河・副露・抜いた北を並べる。
 * 伏せている手牌は「裏」と読む。
 *
 * @param snapshot 卓に描いている局面
 */
export function TableNarration({
  playback,
  snapshot,
}: {
  playback: Pick<Playback, "seat" | "reveal">;
  snapshot: Snapshot;
}) {
  const { t } = useLanguage();
  const names = usePlayerNames();
  const { seat, reveal } = playback;
  const list = (tiles: readonly string[]) =>
    tiles.map((tile) => tileName(tile, t)).join(t("replay.listSeparator"));
  return (
    <div className="em-sr-only">
      {snapshot.players.map((player) => {
        const name = names.name(player.name, player.seat),
          visible = reveal || player.seat === seat;
        return (
          <section key={player.seat} aria-label={t("replay.hand", { name })}>
            <p>
              {t("replay.labelValue", {
                label: t("replay.hand", { name }),
                value: visible ? list(player.hand) : t("tile.back"),
              })}
            </p>
            {player.draw && (
              <p>
                {t("replay.labelValue", {
                  label: t("replay.draw"),
                  value: visible ? tileName(player.draw, t) : t("tile.back"),
                })}
              </p>
            )}
            <p>
              {t("replay.labelValue", {
                label: t("replay.river", { name }),
                value: list(
                  player.river
                    .filter((tile) => !tile.called)
                    .map((tile) => tile.tile),
                ),
              })}
            </p>
            <p>
              {t("replay.labelValue", {
                label: t("replay.melds", { name }),
                value: player.melds
                  .map((meld) => list(meld.tiles))
                  .join(t("replay.meldSeparator")),
              })}
            </p>
            {player.nuki > 0 && (
              <p>
                {t("replay.labelValue", {
                  label: t("replay.nuki", { name }),
                  value: list(Array<string>(player.nuki).fill("N")),
                })}
              </p>
            )}
          </section>
        );
      })}
    </div>
  );
}
