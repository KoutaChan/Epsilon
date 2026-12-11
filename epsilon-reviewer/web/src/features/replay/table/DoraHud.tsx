import { Tile, tileName } from "../../../components/Tile";
import { BACK } from "../../../components/tileAssets.ts";
import { useLanguage } from "../../../language/LanguageProvider";
import type { Snapshot } from "../model/types.ts";
import { ScenarioPick } from "../scenario/ScenarioTargets";
import type { Scenario } from "../scenario/useScenario.ts";
import type { TableElements } from "./tableElements.ts";

/** ドラ表示牌の枠の数。めくっていない枠は裏向きの牌で埋める。 */
const DORA_SLOTS = 5;

/**
 * 卓の左上のドラ表示。ドラ表示牌と、供託・本場の本数を出す。もしもで編集している間は、めくってある牌と本数を
 * 押して変えられる。
 *
 * @param snapshot 卓に描いている局面
 */
export function DoraHud({
  elements,
  snapshot,
  scenario,
}: {
  elements: TableElements;
  snapshot: Snapshot;
  scenario: Scenario;
}) {
  const { t } = useLanguage();
  const { editing } = scenario;
  const sticks = [
    {
      kind: "kyotaku" as const,
      label: t("replay.kyotakuCount", { count: snapshot.kyotaku }),
      content: (
        <>
          <span className="em-point-stick is-riichi" aria-hidden="true" />
          <span aria-hidden="true">{t("replay.kyotaku")}</span>
          <strong aria-hidden="true">{snapshot.kyotaku}</strong>
        </>
      ),
    },
    {
      kind: "honba" as const,
      label: t("replay.honbaCount", { count: snapshot.honba }),
      content: (
        <>
          <span className="em-point-stick" aria-hidden="true" />
          <span aria-hidden="true">{t("replay.honba")}</span>
          <strong aria-hidden="true">{snapshot.honba}</strong>
        </>
      ),
    },
  ];
  return (
    <div
      className="em-dora-hud"
      ref={elements.dora}
      aria-label={t("replay.dora")}
    >
      <div className="em-dora">
        {Array.from({ length: DORA_SLOTS }, (_, index) => {
          const tile = snapshot.dora[index] ?? BACK;
          return editing && index < snapshot.dora.length ? (
            <ScenarioPick
              key={index}
              scenario={scenario}
              target={{ kind: "dora", index }}
              className="em-scenario-dora"
              label={t("scenario.targetValue", {
                target: t("scenario.dora"),
                value: tileName(tile, t),
              })}
            >
              <Tile tile={tile} />
            </ScenarioPick>
          ) : (
            <Tile key={index} tile={tile} />
          );
        })}
      </div>
      <span className="em-dora-count">
        {sticks.map(({ kind, label, content }) =>
          editing ? (
            <ScenarioPick
              key={kind}
              scenario={scenario}
              target={{ kind }}
              className="em-dora-stat"
              label={label}
            >
              {content}
            </ScenarioPick>
          ) : (
            <span key={kind} className="em-dora-stat" aria-label={label}>
              {content}
            </span>
          ),
        )}
      </span>
    </div>
  );
}
