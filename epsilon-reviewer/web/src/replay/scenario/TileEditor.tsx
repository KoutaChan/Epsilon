import { useLanguage } from "../../language/useLanguage";
import { Tile, tileName } from "../../ui/Tile";
import { usePlayerName } from "../usePlayerName.ts";
import {
  riverTile,
  tileAt,
  withRiverTile,
  withTile,
  type RiverSpot,
  type TileSpot,
} from "./edit.ts";
import { EditorFrame } from "./EditorFrame";
import { tileChoices, type TileChoice } from "./limits.ts";
import { useEditing } from "./useEditing.ts";

/** 牌を一覧から選び直す。選んだら閉じる。 */
export function TileEditor({ spot }: { spot: TileSpot }) {
  const { t } = useLanguage();
  const { base, table, original, select, change } = useEditing();
  const title = useTileTitle(spot);
  const style = useDiscardStyle();
  const before = tileName(tileAt(original, spot), t);
  return (
    <EditorFrame
      spot={spot}
      title={title}
      was={
        spot.kind === "river"
          ? t("scenario.tileStyle", {
              tile: before,
              style: style(riverTile(original, spot).tsumogiri === true),
            })
          : before
      }
    >
      {/* 自分の打牌が手出しかツモ切りかは、その牌が配牌とツモのどちらで来たかで決まるので、変えさせない。 */}
      {spot.kind === "river" && spot.seat !== base.seat && (
        <DiscardStyle spot={spot} />
      )}
      <div
        className="em-scenario-palette"
        role="group"
        aria-label={t("scenario.palette")}
      >
        {tileChoices(base, table, spot).map((row, index) => (
          <div key={index}>
            {row.map((choice) => (
              <PaletteTile
                key={choice.tile}
                {...choice}
                onPick={() => {
                  change(withTile(table, spot, choice.tile));
                  select(null);
                }}
              />
            ))}
          </div>
        ))}
      </div>
    </EditorFrame>
  );
}

function useDiscardStyle(): (tsumogiri: boolean) => string {
  const { t } = useLanguage();
  return (tsumogiri) =>
    t(tsumogiri ? "scenario.tsumogiri" : "scenario.tedashi");
}

function useTileTitle(spot: TileSpot): string {
  const { t } = useLanguage();
  const nameOf = usePlayerName();
  const { original, handOrigins } = useEditing();
  switch (spot.kind) {
    case "river": {
      const title = t("scenario.turn", {
        name: nameOf(spot.seat),
        turn: spot.index + 1,
      });
      return riverTile(original, spot).riichi
        ? t("scenario.withRiichi", {
            title,
            riichi: t("scenario.riichiTile"),
          })
        : title;
    }
    case "dora":
      return original.dora.length > 1
        ? t("scenario.doraNumbered", { number: spot.index + 1 })
        : t("scenario.dora");
    // 手牌は、今の並びで何枚目かを出す。
    case "hand": {
      const position = handOrigins.indexOf(spot.index);
      return position < 0
        ? t("scenario.drawTile")
        : t("scenario.handTile", { number: position + 1 });
    }
  }
}

/** 他家の打牌の、手出しとツモ切りの切り替え。 */
function DiscardStyle({ spot }: { spot: RiverSpot }) {
  const { t } = useLanguage();
  const { table, change } = useEditing();
  const style = useDiscardStyle();
  const tile = riverTile(table, spot);
  return (
    <div
      className="em-scenario-segment"
      role="group"
      aria-label={t("scenario.discardStyle")}
    >
      {[false, true].map((tsumogiri) => (
        <button
          key={String(tsumogiri)}
          aria-pressed={(tile.tsumogiri === true) === tsumogiri}
          onClick={() =>
            change(
              withRiverTile(table, spot, {
                ...tile,
                tsumogiri: tsumogiri || undefined,
              }),
            )
          }
        >
          {style(tsumogiri)}
        </button>
      ))}
    </div>
  );
}

function PaletteTile({
  tile,
  visible,
  current,
  full,
  onPick,
}: TileChoice & { onPick: () => void }) {
  const { t } = useLanguage();
  const name = tileName(tile, t);
  const label = current
    ? t("scenario.tileCurrent", { tile: name })
    : full
      ? t("scenario.tileFull", { tile: name })
      : t("scenario.tileVisible", { tile: name, count: visible });
  return (
    <button
      className="em-scenario-tile"
      aria-pressed={current}
      disabled={full}
      aria-label={label}
      title={label}
      onClick={onPick}
    >
      <Tile tile={tile} />
    </button>
  );
}
