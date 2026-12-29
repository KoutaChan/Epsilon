import { roundName } from "../../language/format";
import { useLanguage } from "../../language/useLanguage";
import { useReplay } from "../ReplayContext.ts";
import { CandidateList } from "../review/CandidateList";
import { ScenarioPanel } from "../scenario/ScenarioPanel";
import { ScenarioTargets } from "../scenario/ScenarioTargets";
import { DoraHud } from "./DoraHud";
import { PlayerLabels } from "./PlayerLabels";
import type { TableTargets } from "./renderer/types.ts";
import { TableNarration } from "./TableNarration";

/**
 * 卓に重ねる DOM。卓の絵は、描画がこの中の .em-board に合わせて描く。もしもの局面を出している間は、卓の上の文字もその
 * 局面に合わせる。
 *
 * @param targets もしもの当たり判定の形。求めていない間は null
 */
export function TableOverlay({ targets }: { targets: TableTargets | null }) {
  const { t } = useLanguage();
  const { playback, scenario, screen, elements } = useReplay();
  return (
    <div
      className="em-table-surface"
      inert={playback.position.stage !== "table"}
    >
      <section
        className="em-board"
        ref={elements.board}
        aria-label={t("replay.board", { round: roundName(playback.round, t) })}
      >
        <DoraHud />
        {scenario.editing && targets && <ScenarioTargets targets={targets} />}
        <PlayerLabels />
        {screen.layout === "desktop" && screen.style === "modern" && (
          <CandidateColumn />
        )}
        {scenario.active && screen.scenarioPanel && <ScenarioPanel />}
        <TableNarration />
      </section>
    </div>
  );
}

/** 卓の左に重ねる候補の欄。候補のある位置と、見出しのボタンで終えられるように、もしもの間に出す。 */
function CandidateColumn() {
  const { t } = useLanguage();
  const { scenario, elements } = useReplay();
  const shown = scenario.active || scenario.candidates.length > 0;
  return (
    <section
      className="em-action-candidates"
      ref={elements.candidates}
      aria-label={t("replay.topCandidates")}
      hidden={!shown}
      data-scenario={scenario.listStatus}
    >
      {shown && <CandidateList />}
    </section>
  );
}
