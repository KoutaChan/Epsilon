import { useLanguage } from "../../language/useLanguage";
import { Tile, tileName } from "../../ui/Tile";
import { BACK } from "../../ui/tileAssets.ts";
import { useReplay } from "../ReplayContext.ts";
import { ScenarioPick } from "../scenario/ScenarioTargets";

/** ドラ表示牌の枠の数。めくっていない枠は裏向きの牌で埋める。 */
const DORA_SLOTS = 5;

const STICKS = [
  { kind: "kyotaku", label: "replay.kyotakuCount", stick: "is-riichi" },
  { kind: "honba", label: "replay.honbaCount", stick: "" },
] as const;

/**
 * 卓の左上のドラ表示。ドラ表示牌と、供託・本場の本数を出す。もしもで編集している間は、めくってある牌と本数を押して
 * 変えられる。
 */
export function DoraHud() {
  const { t } = useLanguage();
  const { scenario, elements } = useReplay();
  const { table, editing } = scenario;
  return (
    <div
      className="em-dora-hud"
      ref={elements.dora}
      aria-label={t("replay.dora")}
    >
      <div className="em-dora">
        {Array.from({ length: DORA_SLOTS }, (_, index) => {
          const tile = table.dora[index];
          return editing && tile ? (
            <ScenarioPick
              key={index}
              spot={{ kind: "dora", index }}
              className="em-scenario-dora"
              label={t("scenario.targetValue", {
                target: t("scenario.dora"),
                value: tileName(tile, t),
              })}
            >
              <Tile tile={tile} />
            </ScenarioPick>
          ) : (
            <Tile key={index} tile={tile ?? BACK} />
          );
        })}
      </div>
      <span className="em-dora-count">
        {STICKS.map(({ kind, label: key, stick }) => {
          const label = t(key, { count: table[kind] });
          const content = (
            <>
              <span className={`em-point-stick ${stick}`} aria-hidden="true" />
              <span aria-hidden="true">{t(`replay.${kind}`)}</span>
              <strong aria-hidden="true">{table[kind]}</strong>
            </>
          );
          return editing ? (
            <ScenarioPick
              key={kind}
              spot={{ kind }}
              className="em-dora-stat"
              label={label}
            >
              {content}
            </ScenarioPick>
          ) : (
            <span key={kind} className="em-dora-stat" aria-label={label}>
              {content}
            </span>
          );
        })}
      </span>
    </div>
  );
}
