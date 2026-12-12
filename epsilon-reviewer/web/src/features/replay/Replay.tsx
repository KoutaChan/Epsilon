import { RefreshCw } from "lucide-react";
import { useState } from "react";
import { roundName } from "../../language/format";
import { useLanguage } from "../../language/LanguageProvider";
import type { ScenarioClient } from "../../review-entry.ts";
import { describeReplayEvent } from "./model/recentEvents.ts";
import type { Timelines } from "./model/timeline.ts";
import type { ReplayModel } from "./model/types.ts";
import { PlayerNamesProvider, usePlayerNames } from "./names/playerNames.tsx";
import { OutcomeScreen } from "./outcome/OutcomeScreen";
import { PlaybackControls } from "./playback/PlaybackControls";
import { useDecisionJumps } from "./playback/useDecisionJumps.ts";
import { usePlayback } from "./playback/usePlayback.ts";
import { replayEventText } from "./review/RecentEventList";
import { PanelDetail, PortraitDetail } from "./review/ReviewDetail";
import { targetKey } from "./scenario/scenario.ts";
import { ScenarioEditor } from "./scenario/ScenarioPanel";
import { useScenario } from "./scenario/useScenario.ts";
import { RotateHint } from "./screen/RotateHint";
import {
  isBelow,
  isPanel,
  LAYOUT_OF,
  REVIEW_PLACE,
  scenarioPlace,
} from "./screen/screenForm.ts";
import { screenAttributes, screenVariables } from "./screen/screenStyle.ts";
import { useRotateHint } from "./screen/useRotateHint.ts";
import { useScreen } from "./screen/useScreen.ts";
import { createTableElements } from "./table/tableElements.ts";
import { TableOverlay } from "./table/TableOverlay";
import { useTableRenderer } from "./table/useTableRenderer.ts";

import "./styles/index.css";

interface ReplayProps {
  model: ReplayModel;
  timelines: Timelines;
  initialSeat: number;
  /** もしもの解析を頼む先。もしもを使えない画面（共有された解析結果）では null。 */
  client: ScenarioClient | null;
  /** 共有の画面を開く。共有できない画面では null。 */
  onShare: (() => void) | null;
  backLabel: string;
  onBack: () => void;
}

export function Replay(props: ReplayProps) {
  return (
    <PlayerNamesProvider>
      <ReplayScreen {...props} />
    </PlayerNamesProvider>
  );
}

/**
 * 再生の画面。再生の位置、もしも、画面の形、卓の描画を作り、形に合わせて卓のまわりの部品を並べる。
 * 局と対局の結果の位置では、卓の上に結果の画面を重ねる。解析の欄のある形では、その間も欄を使える。
 */
function ReplayScreen({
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
  const screen = useScreen(elements.root);
  const { form } = screen;
  const place = REVIEW_PLACE[form];
  const playback = usePlayback(model, timelines, initialSeat, isPanel(place));
  const scenario = useScenario(playback, client);
  const table = useTableRenderer(elements, playback, screen, {
    snapshot: scenario.display,
    targets: scenario.editing,
  });
  const controlsPlace = scenarioPlace(screen.frame, form);
  const rotateHint = useRotateHint(LAYOUT_OF[form] === "portrait");
  const jumps = useDecisionJumps(playback, timelines);
  const share =
    onShare &&
    (() => {
      playback.dispatch({ type: "pause" });
      onShare();
    });
  const { round, event, eventPrevious, seat, reveal, stage } = playback;
  const playbackControls = (
    <PlaybackControls
      elements={elements}
      playback={playback}
      jumps={isPanel(place) ? jumps : null}
      onBack={onBack}
      backLabel={backLabel}
      onShare={share}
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
        data-layout={LAYOUT_OF[form]}
        data-sidebar={form === "sidebar" || undefined}
        {...screenAttributes(screen)}
        style={screenVariables(screen)}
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
          {!isPanel(place) && playbackControls}
          {isPanel(place) && (
            <PanelDetail
              elements={elements}
              playback={playback}
              scenario={scenario}
              controls={playbackControls}
              scenarioPlace={controlsPlace}
            />
          )}
          {place === "list" && (
            <PortraitDetail
              elements={elements}
              playback={playback}
              scenario={scenario}
            />
          )}
          <TableOverlay
            elements={elements}
            playback={playback}
            scenario={scenario}
            targets={table.targets}
            place={place}
            scenarioPlace={controlsPlace}
          />
          {/* 編集の吹き出しは卓の外の層に浮かべ、手牌の上にある再生の操作より手前に出す。 */}
          {stage === "table" &&
            !isBelow(place) &&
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
              elements={elements}
              playback={playback}
              onBack={onBack}
              backLabel={backLabel}
              onShare={share}
            />
          )}
          {table.error && stage === "table" && (
            <div className="render-error" role="alert">
              <p>{t("errors.renderer_failed")}</p>
              <button onClick={table.retry}>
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
