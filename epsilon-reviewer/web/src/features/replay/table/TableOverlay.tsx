import { roundName } from "../../../language/format";
import { useLanguage } from "../../../language/LanguageProvider";
import type { Playback } from "../playback/usePlayback.ts";
import { CandidateList } from "../review/CandidateList";
import { ScenarioControls } from "../scenario/ScenarioPanel";
import { ScenarioTargets } from "../scenario/ScenarioTargets";
import type { Scenario } from "../scenario/useScenario.ts";
import {
  isOnTable,
  type ReviewPlace,
  type ScenarioPlace,
} from "../screen/screenForm.ts";
import { DoraHud } from "./DoraHud";
import { PlayerLabels } from "./PlayerLabels";
import type { TableTargets } from "./renderer/types.ts";
import type { TableElements } from "./tableElements.ts";
import { TableNarration } from "./TableNarration";

/**
 * 卓に重ねる DOM。ドラ表示、名札、もしもの当たり判定と操作、読み上げの文を出す。解析の内容を卓に重ねる形では、
 * AI の候補欄も出す。候補欄は、候補のある位置と、もしもの間（見出しのボタンでもしもを終えられるように）に出す。
 * 卓の絵は、描画がこの中の .em-board に canvas を置いて描く。
 *
 * @param targets もしもの当たり判定の形。求めていない間は null
 * @param place 解析の内容を出す所
 * @param scenarioPlace もしもの操作を出す所と形。卓の右上に開く形のときだけ、ここに操作を出す
 */
export function TableOverlay({
  elements,
  playback,
  scenario,
  targets,
  place,
  scenarioPlace,
}: {
  elements: TableElements;
  playback: Playback;
  scenario: Scenario;
  targets: TableTargets | null;
  place: ReviewPlace;
  scenarioPlace: ScenarioPlace;
}) {
  const { t } = useLanguage();
  // もしもの局面を出している間は、卓の上の文字もその局面に合わせる。
  const snapshot = scenario.display;
  const listed = scenario.active || scenario.candidates.length > 0;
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
            hidden={!listed}
            data-scenario={scenario.active ? scenario.listStatus : undefined}
          >
            {listed && (
              <CandidateList scenario={scenario} playback={playback} />
            )}
          </section>
        )}
        {scenario.active && isOnTable(scenarioPlace) && (
          <ScenarioControls
            elements={elements}
            scenario={scenario}
            playback={playback}
            place={scenarioPlace}
          />
        )}
        <TableNarration playback={playback} snapshot={snapshot} />
      </section>
    </div>
  );
}
