import { useLayoutEffect, useRef, type ReactNode } from "react";
import { useLanguage } from "../../../language/LanguageProvider";
import { usePlayerNames } from "../names/playerNames.tsx";
import type { Playback } from "../playback/usePlayback.ts";
import { ScenarioControls, ScenarioEditor } from "../scenario/ScenarioPanel";
import { targetKey } from "../scenario/scenario.ts";
import type { Scenario } from "../scenario/useScenario.ts";
import type { ScenarioPlace } from "../screen/screenForm.ts";
import type { TableElements } from "../table/tableElements.ts";
import { CandidateList } from "./CandidateList";
import { DecisionSummary } from "./DecisionSummary";
import { RecentEventList } from "./RecentEventList";

/**
 * 卓の外に解析の内容を並べる欄。Sidebar の見せ方の解析の欄は、局と対局の結果の画面の間も卓の画面と同じに使える。
 * 縦の画面の Modern の一覧は、結果の画面の間は隠れるので押せなくする。
 */
function DetailFrame({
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
      inert={playback.stage !== "table" && !playback.controlsOnResults}
      data-scenario={scenario.active ? scenario.listStatus : undefined}
    >
      {children}
    </aside>
  );
}

/**
 * Sidebar の見せ方の解析の欄。横長の画面では卓の右に、縦の画面では卓の下に置く。上から、AI の全部の候補、この局と
 * 対局全体の解析の指標、再生の操作を並べる。候補の見出し（もしものボタンを含む）は、候補の無い位置でも出す。
 *
 * @param controls 再生の操作（悪手・不一致への移動のボタンを含む）
 * @param scenarioPlace もしもの操作を出す所と形。head では候補の枠の先頭に置き、編集している間は候補の代わりに編集の
 *   欄を出す。bar では候補の枠と指標の間に 1 行で置く。卓の右上に開く形ではこの欄に置かない。head のほかでは、編集の
 *   欄は卓の上に浮かべる
 */
export function PanelDetail({
  elements,
  playback,
  scenario,
  controls,
  scenarioPlace,
}: {
  elements: TableElements;
  playback: Playback;
  scenario: Scenario;
  controls: ReactNode;
  scenarioPlace: ScenarioPlace;
}) {
  const { t } = useLanguage();
  const { candidates } = scenario;
  const inlineScenario = scenarioPlace === "head";
  // 候補の枠は全部の候補を並べて送れるので、判断が変わったら先頭へ戻す。
  const candidatesBox = useRef<HTMLElement>(null);
  useLayoutEffect(() => {
    if (candidatesBox.current) candidatesBox.current.scrollTop = 0;
  }, [candidates]);
  return (
    <DetailFrame playback={playback} scenario={scenario}>
      <section className="em-review-candidates" ref={candidatesBox}>
        {inlineScenario && scenario.active && (
          <ScenarioControls
            elements={elements}
            scenario={scenario}
            playback={playback}
            place={scenarioPlace}
          />
        )}
        <CandidateList scenario={scenario} playback={playback} detail all>
          {inlineScenario && scenario.editing && scenario.selection ? (
            <ScenarioEditor
              key={targetKey(scenario.selection)}
              scenario={scenario}
              playback={playback}
              floating={false}
            />
          ) : candidates.length === 0 ? (
            <p className="em-review-empty">{t("replay.noCandidates")}</p>
          ) : null}
        </CandidateList>
      </section>
      {scenarioPlace === "bar" && scenario.active && (
        <ScenarioControls
          elements={elements}
          scenario={scenario}
          playback={playback}
          place={scenarioPlace}
        />
      )}
      <section className="em-review-stats">
        <DecisionSummary playback={playback} />
      </section>
      <section className="em-review-controls">{controls}</section>
    </DetailFrame>
  );
}

/**
 * 縦の画面の Modern の見せ方の、卓の下の一覧。先頭にもしもの操作を置き、その下に AI の候補を出す。もしもで編集して
 * いる間は、候補の見出しの下に編集の欄を出す。もしもの間でなく、候補も無い位置では、直近の行動を出す。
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
    <DetailFrame playback={playback} scenario={scenario}>
      {scenario.active && (
        <ScenarioControls
          elements={elements}
          scenario={scenario}
          playback={playback}
          place="head"
        />
      )}
      {scenario.active || scenario.candidates.length > 0 ? (
        <CandidateList scenario={scenario} playback={playback} detail>
          {scenario.editing && scenario.selection ? (
            <ScenarioEditor
              key={targetKey(scenario.selection)}
              scenario={scenario}
              playback={playback}
              floating={false}
            />
          ) : null}
        </CandidateList>
      ) : (
        <RecentEventList
          events={playback.recentEvents}
          reveal={playback.reveal}
          seat={seat}
          perspective={names.name(snapshot.players[seat]!.name, seat)}
        />
      )}
    </DetailFrame>
  );
}
