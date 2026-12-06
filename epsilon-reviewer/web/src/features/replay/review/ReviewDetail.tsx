import { useLayoutEffect, useRef, type ReactNode } from "react";
import { useLanguage } from "../../../language/LanguageProvider";
import { usePlayerNames } from "../names/playerNames.tsx";
import type { Playback } from "../playback/usePlayback.ts";
import { ScenarioControls, ScenarioEditor } from "../scenario/ScenarioPanel";
import { targetKey } from "../scenario/scenario.ts";
import type { Scenario } from "../scenario/useScenario.ts";
import type { TableElements } from "../table/tableElements.ts";
import { CandidateList } from "./CandidateList";
import { DecisionSummary } from "./DecisionSummary";
import { RecentEventList } from "./RecentEventList";

/** 卓の外に解析の内容を並べる欄。局と対局の結果の画面の間は押せなくする。 */
function ReviewDetail({
  playback,
  scenario,
  children,
}: {
  playback: Playback;
  scenario: Scenario;
  children: ReactNode;
}) {
  const { t } = useLanguage();
  return (
    <aside
      className="em-review-detail"
      aria-label={t("replay.details")}
      inert={playback.stage !== "table"}
      data-scenario={scenario.active ? scenario.listStatus : undefined}
    >
      {children}
    </aside>
  );
}

/**
 * Sidebar の卓の右の欄。上から、AI の全部の候補、この局と対局全体の解析の指標、再生の操作を並べる。
 *
 * @param controls 再生の操作（悪手・不一致への移動のボタンを含む）
 */
export function SidebarDetail({
  playback,
  scenario,
  controls,
}: {
  playback: Playback;
  scenario: Scenario;
  controls: ReactNode;
}) {
  const { t } = useLanguage();
  const { candidates } = scenario;
  // 候補の枠は全部の候補を並べて送れるので、判断が変わったら先頭へ戻す。
  const candidatesBox = useRef<HTMLElement>(null);
  useLayoutEffect(() => {
    if (candidatesBox.current) candidatesBox.current.scrollTop = 0;
  }, [candidates]);
  return (
    <ReviewDetail playback={playback} scenario={scenario}>
      <section className="em-review-candidates" ref={candidatesBox}>
        {candidates.length > 0 ? (
          <CandidateList scenario={scenario} detail all />
        ) : (
          <p className="em-review-empty">{t("replay.noCandidates")}</p>
        )}
      </section>
      <section className="em-review-stats">
        <DecisionSummary playback={playback} />
      </section>
      <section className="em-review-controls">{controls}</section>
    </ReviewDetail>
  );
}

/**
 * 縦の画面の、卓の下の一覧。先頭にもしもの操作を置き、その下に AI の候補を出す。候補の無い位置では直近の行動を出し、
 * もしもで編集している間は編集の欄を出す。
 */
export function PortraitDetail({
  elements,
  playback,
  scenario,
}: {
  elements: TableElements;
  playback: Playback;
  scenario: Scenario;
}) {
  const names = usePlayerNames();
  const { snapshot, seat } = playback;
  return (
    <ReviewDetail playback={playback} scenario={scenario}>
      {scenario.active && (
        <ScenarioControls
          elements={elements}
          scenario={scenario}
          playback={playback}
        />
      )}
      {scenario.editing && scenario.selection ? (
        <ScenarioEditor
          key={targetKey(scenario.selection)}
          scenario={scenario}
          playback={playback}
          floating={false}
        />
      ) : scenario.candidates.length > 0 ? (
        <CandidateList scenario={scenario} detail />
      ) : (
        !scenario.active && (
          <RecentEventList
            events={playback.recentEvents}
            reveal={playback.reveal}
            seat={seat}
            perspective={names.name(snapshot.players[seat]!.name, seat)}
          />
        )
      )}
    </ReviewDetail>
  );
}
