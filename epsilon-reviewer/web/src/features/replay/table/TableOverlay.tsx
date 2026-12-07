import { roundName } from "../../../language/format";
import { useLanguage } from "../../../language/LanguageProvider";
import type { Playback } from "../playback/usePlayback.ts";
import { CandidateList } from "../review/CandidateList";
import { ScenarioControls } from "../scenario/ScenarioPanel";
import { ScenarioTargets } from "../scenario/ScenarioTargets";
import type { Scenario } from "../scenario/useScenario.ts";
import { isBelow, type ReviewPlace } from "../screen/screenForm.ts";
import { DoraHud } from "./DoraHud";
import { PlayerLabels } from "./PlayerLabels";
import type { TableTargets } from "./renderer/types.ts";
import type { TableElements } from "./tableElements.ts";
import { TableNarration } from "./TableNarration";

/**
 * 卓に重ねる DOM。ドラ表示、名札、もしもの当たり判定と操作、読み上げの文を出す。解析の内容を卓に重ねる形では、
 * AI の候補欄も出す。卓の絵は、描画がこの中の .em-board に canvas を置いて描く。
 *
 * @param targets もしもの当たり判定の形。求めていない間は null
 * @param place 解析の内容を出す所
 */
export function TableOverlay({
  elements,
  playback,
  scenario,
  targets,
  place,
}: {
  elements: TableElements;
  playback: Playback;
  scenario: Scenario;
  targets: TableTargets | null;
  place: ReviewPlace;
}) {
  const { t } = useLanguage();
  // もしもの局面を出している間は、卓の上の文字もその局面に合わせる。
  const snapshot = scenario.display;
  return (
    <div className="em-table-surface" inert={playback.stage !== "table"}>
      <section
        className="em-board"
        ref={elements.board}
        aria-label={t("replay.board", {
          round: roundName(playback.round, t),
        })}
      >
        <DoraHud elements={elements} snapshot={snapshot} scenario={scenario} />
        {scenario.editing && targets && (
          <ScenarioTargets
            scenario={scenario}
            targets={targets}
            playback={playback}
          />
        )}
        <PlayerLabels
          elements={elements}
          playback={playback}
          snapshot={snapshot}
        />
        {place === "table" && (
          <section
            className="em-action-candidates"
            ref={elements.candidates}
            aria-label={t("replay.topCandidates")}
            hidden={scenario.candidates.length === 0}
            data-scenario={scenario.active ? scenario.listStatus : undefined}
          >
            {scenario.candidates.length > 0 && (
              <CandidateList
                scenario={scenario}
                reward={playback.model.model.reward}
              />
            )}
          </section>
        )}
        {scenario.active && !isBelow(place) && (
          <ScenarioControls
            elements={elements}
            scenario={scenario}
            playback={playback}
          />
        )}
        <TableNarration playback={playback} snapshot={snapshot} />
      </section>
    </div>
  );
}
