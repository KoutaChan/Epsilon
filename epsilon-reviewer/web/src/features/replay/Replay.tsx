import {
  DESKTOP_CANDIDATE_REFERENCE_HEIGHT,
  DESKTOP_REFERENCE_WIDTH,
} from "./renderer/tableMetrics.ts";
import { useLayoutEffect, useRef, useState, type CSSProperties } from "react";
import { RefreshCw } from "lucide-react";
import { roundName } from "../../language/format";
import { useLanguage } from "../../language/LanguageProvider";
import type { ScenarioClient } from "../../review-entry.ts";
import { CandidateList } from "./CandidateList";
import { DecisionSummary } from "./DecisionSummary";
import { describeReplayEvent } from "./model/recentEvents.ts";
import type { Timelines } from "./model/timeline.ts";
import type { ReplayModel } from "./model/types.ts";
import { OutcomeScreen } from "./OutcomeScreen";
import { PlaybackControls } from "./PlaybackControls";
import { PlayerNamesProvider, usePlayerNames } from "./playerNames.tsx";
import { RecentEventList, replayEventText } from "./RecentEventList";
import { RotateHint } from "./RotateHint";
import { ScenarioControls, ScenarioEditor } from "./ScenarioPanel";
import { targetKey } from "./scenario/scenario.ts";
import { useScenario } from "./scenario/useScenario.ts";
import { createTableElements } from "./tableElements.ts";
import { TableOverlay } from "./TableOverlay";
import { usePlayback } from "./usePlayback.ts";
import { useRotateHint } from "./useRotateHint.ts";
import { useDecisionJumps } from "./useDecisionJumps.ts";
import { useTableRenderer } from "./useTableRenderer.ts";
import "./table.css";

interface ReplayProps {
  model: ReplayModel;
  timelines: Timelines;
  initialSeat: number;
  client: ScenarioClient | null;
  onShare: (() => void) | null;
  backLabel: string;
  onBack: () => void;
}

export function Replay(props: ReplayProps) {
  return (
    <PlayerNamesProvider>
      <ReplayTable {...props} />
    </PlayerNamesProvider>
  );
}

function ReplayTable({
  model,
  timelines,
  initialSeat,
  client,
  onShare,
  backLabel,
  onBack,
}: ReplayProps) {
  const { t } = useLanguage();
  const names = usePlayerNames();
  const [elements] = useState(createTableElements);
  const playback = usePlayback(model, timelines, initialSeat);
  const scenario = useScenario(playback, client);
  const share =
    onShare &&
    (() => {
      playback.dispatch({ type: "pause" });
      onShare();
    });
  const {
    round,
    snapshot,
    event,
    eventPrevious,
    recentEvents,
    seat,
    reveal,
    stage,
  } = playback;
  const { candidates, comparison } = scenario;
  const { viewport, layout, sidebar, targets, error, retry } = useTableRenderer(
    elements,
    playback,
    {
      snapshot: scenario.display,
      targets: scenario.editing,
    },
  );
  const rotateHint = useRotateHint(layout === "portrait");
  // Sidebar の候補の枠は全部の候補を並べて送れるので、判断が変わったら先頭へ戻す。
  const candidatesBox = useRef<HTMLElement>(null);
  useLayoutEffect(() => {
    if (candidatesBox.current) candidatesBox.current.scrollTop = 0;
  }, [candidates]);
  const jumps = useDecisionJumps(playback, timelines);
  const doraTile =
    layout === "desktop"
      ? Math.round(viewport.width / 30)
      : layout === "landscape"
        ? 24
        : 23;
  const style = {
    "--em-pc-ui-scale": String(viewport.width / DESKTOP_REFERENCE_WIDTH),
    // 卓の左に重ねる候補欄は、上家（画面の左）の名札の下から画面の下端までに収める。横長で高さの低い画面では、
    // 高さに合わせて縮める。
    "--em-pc-candidate-scale": String(
      Math.min(
        viewport.width / DESKTOP_REFERENCE_WIDTH,
        viewport.height / DESKTOP_CANDIDATE_REFERENCE_HEIGHT,
      ),
    ),
    "--em-dora-tile": `${doraTile}px`,
    "--em-dora-width": `${doraTile * 5 + 22}px`,
    "--em-hud-inset": layout === "portrait" ? "10px" : "16px",
  } as CSSProperties;
  const candidateList = (
    <CandidateList
      candidates={candidates}
      comparison={comparison}
      detail
      all={sidebar}
      onCall={scenario.branchTo}
      afterCall={
        scenario.branch?.status === "done" ? scenario.branch.call : null
      }
      onLeave={scenario.leaveBranch}
    />
  );
  const playbackControls = (
    <PlaybackControls
      elements={elements}
      playback={playback}
      scenario={scenario}
      jumps={sidebar ? jumps : null}
      onBack={onBack}
      backLabel={backLabel}
      onShare={share}
    />
  );
  const recentEventList = (
    <RecentEventList
      events={recentEvents}
      reveal={reveal}
      seat={seat}
      perspective={names.name(snapshot.players[seat]!.name, seat)}
    />
  );
  return (
    <div
      id="epsilon-review-material"
      ref={elements.root}
      className="review-root"
      data-stage={stage}
      aria-label={t("replay.title")}
    >
      <div
        className="em-device"
        ref={elements.device}
        data-layout={layout}
        data-sidebar={sidebar || undefined}
        style={style}
      >
        <div className="em-app">
          <span className="em-current em-sr-only" aria-live="polite">
            {t("replay.current", {
              round: roundName(round, t),
              event: replayEventText(
                describeReplayEvent(event, eventPrevious, reveal, seat),
                t,
                names,
              ),
            })}
          </span>
          {!sidebar && playbackControls}
          {/* Sidebar の見せ方では卓の右の欄に、上から AI の候補、この局と対局全体の解析の指標、再生の操作と悪手・不一致への
              移動を並べる。この欄は局と対局の結果の画面の間も出したまま、押せなくする。縦の画面では卓の下の一覧の先頭に
              もしもの操作を置き、編集している間は候補の代わりに編集の欄を出す。 */}
          {(sidebar || layout === "portrait") && (
            <aside
              className="em-review-detail"
              aria-label={t("replay.details")}
              inert={stage !== "table"}
              data-scenario={scenario.active ? scenario.listStatus : undefined}
            >
              {sidebar ? (
                <>
                  <section className="em-review-candidates" ref={candidatesBox}>
                    {candidates.length > 0 ? (
                      candidateList
                    ) : (
                      <p className="em-review-empty">
                        {t("replay.noCandidates")}
                      </p>
                    )}
                  </section>
                  <section className="em-review-stats">
                    <DecisionSummary playback={playback} />
                  </section>
                  <section className="em-review-controls">
                    {playbackControls}
                  </section>
                </>
              ) : (
                <>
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
                  ) : candidates.length > 0 ? (
                    candidateList
                  ) : (
                    !scenario.active && recentEventList
                  )}
                </>
              )}
            </aside>
          )}
          <TableOverlay
            elements={elements}
            playback={playback}
            scenario={scenario}
            targets={targets}
            layout={layout}
            candidateColumn={layout === "desktop" && !sidebar}
          />
          {/* 横の画面では、編集の吹き出しを卓の外の層に浮かべ、手牌の上にある再生の操作より手前に出す。 */}
          {stage === "table" &&
            layout !== "portrait" &&
            scenario.editing &&
            scenario.selection && (
              <ScenarioEditor
                key={targetKey(scenario.selection)}
                scenario={scenario}
                playback={playback}
                floating
              />
            )}
          {stage === "table" && rotateHint.visible && (
            <RotateHint onDismiss={rotateHint.dismiss} />
          )}
          {stage !== "table" && (
            <OutcomeScreen
              playback={playback}
              onBack={onBack}
              backLabel={backLabel}
              onShare={share}
            />
          )}
          {error && stage === "table" && (
            <div className="render-error" role="alert">
              <p>{t("errors.renderer_failed")}</p>
              <button onClick={retry}>
                <RefreshCw />
                {t("replay.retryRenderer")}
              </button>
              <button onClick={onBack}>{backLabel}</button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
