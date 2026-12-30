import type { ReactNode } from "react";
import { seatName } from "../../language/format";
import { useLanguage } from "../../language/useLanguage";
import { pressable } from "../../ui/pressable.ts";
import { tileName } from "../../ui/Tile";
import { useReplay } from "../ReplayContext.ts";
import type { ScreenPoint, TableTargets } from "../table/renderer/types.ts";
import { usePlayerName } from "../usePlayerName.ts";
import {
  numberAt,
  riverTile,
  spotKey,
  tileAt,
  type RiverSpot,
  type Spot,
} from "./edit.ts";
import { canEdit } from "./limits.ts";

/** 変えられる所に共通の属性と読み上げの文。変えた所は薄紫、選んでいる所は白の縁で示す。 */
function useSpot(spot: Spot, label: string) {
  const { t } = useLanguage();
  const { changed, editing } = useReplay().scenario;
  const key = spotKey(spot);
  const title = changed.has(key)
    ? t("scenario.changed", { target: label })
    : label;
  const selection = editing!.selection;
  return {
    title,
    choose: () => editing!.select(spot),
    state: {
      "data-scenario-key": key,
      "data-edited": changed.has(key),
      "aria-pressed": selection !== null && spotKey(selection) === key,
      "aria-label": title,
    },
  };
}

/** 卓に重ねる DOM の、変えられる所のボタン。 */
export function ScenarioPick({
  spot,
  label,
  className = "",
  children,
}: {
  spot: Spot;
  label: string;
  className?: string;
  children: ReactNode;
}) {
  const { title, choose, state } = useSpot(spot, label);
  return (
    <button
      type="button"
      className={`em-scenario-pick ${className}`}
      {...state}
      title={title}
      onClick={choose}
    >
      {children}
    </button>
  );
}

/** @param empty まだ物の無い所か */
function Shape({
  spot,
  label,
  points,
  empty = false,
}: {
  spot: Spot;
  label: string;
  points: readonly ScreenPoint[];
  empty?: boolean;
}) {
  const { title, choose, state } = useSpot(spot, label);
  return (
    <polygon
      points={points.map((point) => point.join(",")).join(" ")}
      data-empty={empty || undefined}
      {...state}
      {...pressable(choose)}
    >
      <title>{title}</title>
    </polygon>
  );
}

/**
 * 卓の絵の上に、変えられる所の輪郭を当たり判定として重ねる。手牌は卓の絵より手前に描くので、手牌の輪郭もいちばん後に
 * 重ねる。位置や席を変えた最初の描画では、輪郭はまだ前の局面の物なので、今の局面に牌の無い輪郭は出さない。
 */
export function ScenarioTargets({ targets }: { targets: TableTargets }) {
  const { t, language } = useLanguage();
  const nameOf = usePlayerName();
  const { playback, scenario } = useReplay();
  const { round, seat: viewer } = playback;
  const { table, handOrigins } = scenario.editing!;
  const drawIndex = table.players[viewer]!.hand.length;
  const labelOf = (target: string, value: string) =>
    t("scenario.targetValue", { target, value });
  const ownerOf = (seat: number) => ({
    name: nameOf(seat),
    seat: seatName(seat, round, t),
  });
  const discardLabel = (spot: RiverSpot) => {
    const { tile, tsumogiri } = riverTile(table, spot);
    return labelOf(
      t("scenario.turn", { name: nameOf(spot.seat), turn: spot.index + 1 }),
      t("scenario.tileStyle", {
        tile: tileName(tile, t),
        style: t(tsumogiri ? "scenario.tsumogiri" : "scenario.tedashi"),
      }),
    );
  };
  return (
    <svg
      className="em-scenario-targets"
      role="group"
      aria-label={t("scenario.targets")}
    >
      {targets.scores.map(({ seat, points }) => (
        <Shape
          key={seat}
          spot={{ kind: "score", seat }}
          points={points}
          label={labelOf(
            t("scenario.score", ownerOf(seat)),
            t("scenario.points", {
              points: table.players[seat]!.score.toLocaleString(language),
            }),
          )}
        />
      ))}
      {targets.nuki.map(({ seat, points }) => {
        const spot = { kind: "nuki", seat } as const;
        const count = numberAt(table, spot);
        return (
          <Shape
            key={seat}
            spot={spot}
            points={points}
            empty={count === 0}
            label={labelOf(
              t("scenario.nuki", ownerOf(seat)),
              t("scenario.nukiCount", { count }),
            )}
          />
        );
      })}
      {targets.rivers.map(({ seat, index, points }) => {
        const spot = { kind: "river", seat, index } as const;
        return (
          canEdit(table, spot) && (
            <Shape
              key={spotKey(spot)}
              spot={spot}
              points={points}
              label={discardLabel(spot)}
            />
          )
        );
      })}
      {targets.hands.map(({ index, points }) => {
        const spot = {
          kind: "hand",
          seat: viewer,
          index: handOrigins[index] ?? index,
        } as const;
        return (
          canEdit(table, spot) && (
            <Shape
              key={spotKey(spot)}
              spot={spot}
              points={points}
              label={labelOf(
                index === drawIndex
                  ? t("scenario.drawTile")
                  : t("scenario.handTile", { number: index + 1 }),
                tileName(tileAt(table, spot), t),
              )}
            />
          )
        );
      })}
    </svg>
  );
}
