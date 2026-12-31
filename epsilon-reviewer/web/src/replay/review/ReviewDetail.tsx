import { useLayoutEffect, useRef } from "react";
import { useLanguage } from "../../language/useLanguage";
import { PlaybackControls } from "../playback/PlaybackControls";
import { useReplay } from "../ReplayContext.ts";
import { ScenarioPanel } from "../scenario/ScenarioPanel";
import { CandidateList } from "./CandidateList";
import { RecentEvents } from "./Events";
import { StatisticsTable } from "./Statistics";

/**
 * 卓の外に解析の内容を並べる欄。横長の画面では卓の右に、縦の画面では卓の下に置く。Overlay の見せ方では、欄は結果の画面
 * の間は隠れるので、押せなくする。
 */
export function ReviewDetail() {
  const { t } = useLanguage();
  const { playback, scenario, screen } = useReplay();
  return (
    <aside
      className="em-review-detail"
      aria-label={t("replay.details")}
      inert={playback.position.stage !== "table" && !playback.controlsOnResults}
      data-scenario={scenario.listStatus}
    >
      {screen.style === "sidebar" ? <Panel /> : <List />}
    </aside>
  );
}

/**
 * Sidebar の見せ方の欄。上から、AI の全部の候補、解析の指標、再生の操作を並べる。候補の枠は中で送れるので、候補が
 * 変わったら先頭へ戻す。
 */
function Panel() {
  const { scenario, screen } = useReplay();
  const { active, candidates } = scenario;
  const box = useRef<HTMLElement>(null);
  useLayoutEffect(() => {
    box.current!.scrollTop = 0;
  }, [candidates]);
  return (
    <>
      <section className="em-review-candidates" ref={box}>
        {active && screen.scenario === "head" && <ScenarioPanel />}
        <CandidateList />
      </section>
      {active && screen.scenario === "bar" && <ScenarioPanel />}
      <section className="em-review-stats">
        <StatisticsTable />
      </section>
      <section className="em-review-controls">
        <PlaybackControls />
      </section>
    </>
  );
}

/** 縦の Overlay の見せ方の一覧。もしもの間でなく、候補も無い位置では、直近の行動を出す。 */
function List() {
  const { active, candidates } = useReplay().scenario;
  if (!active && candidates.length === 0) return <RecentEvents />;
  return (
    <>
      {active && <ScenarioPanel />}
      <CandidateList />
    </>
  );
}
