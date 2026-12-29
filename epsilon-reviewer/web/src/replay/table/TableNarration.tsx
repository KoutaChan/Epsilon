import type { PlayerState } from "@epsilon-reviewer/protocol/result";
import { useLanguage } from "../../language/useLanguage";
import { tileName } from "../../ui/Tile";
import { BACK } from "../../ui/tileAssets.ts";
import { useReplay } from "../ReplayContext.ts";
import { usePlayerName } from "../usePlayerName.ts";

/** 卓の牌を、画面には出さずに読み上げる文。席ごとに、手牌・ツモ牌・河・副露・抜いた北を並べる。 */
export function TableNarration() {
  const { t } = useLanguage();
  const nameOf = usePlayerName();
  const { playback, scenario } = useReplay();
  const tilesOf = (tiles: readonly string[]) =>
    tiles.map((tile) => tileName(tile, t)).join(t("replay.listSeparator"));
  const linesOf = (
    { hand, draw, river, melds, nuki }: PlayerState,
    seat: number,
  ): (readonly [label: string, value: string])[] => {
    const name = nameOf(seat);
    const visible = playback.sees(seat);
    return [
      [t("replay.hand", { name }), tilesOf(visible ? hand : [BACK])],
      ...(draw === null
        ? []
        : [[t("replay.draw"), tilesOf([visible ? draw : BACK])] as const]),
      [
        t("replay.river", { name }),
        tilesOf(river.filter((it) => !it.called).map(({ tile }) => tile)),
      ],
      [
        t("replay.melds", { name }),
        melds
          .map(({ tiles }) => tilesOf(tiles))
          .join(t("replay.meldSeparator")),
      ],
      ...(nuki === 0
        ? []
        : [
            [
              t("replay.nuki", { name }),
              tilesOf(Array<string>(nuki).fill("N")),
            ] as const,
          ]),
    ];
  };
  return (
    <div className="em-sr-only">
      {scenario.table.players.map((player, seat) => (
        <section
          key={seat}
          aria-label={t("replay.hand", { name: nameOf(seat) })}
        >
          {linesOf(player, seat).map(([label, value]) => (
            <p key={label}>{t("replay.labelValue", { label, value })}</p>
          ))}
        </section>
      ))}
    </div>
  );
}
