import { RefreshCw } from "lucide-react";
import { useState } from "react";
import { useLanguage } from "../language/useLanguage";
import type { Game } from "./document/types.ts";
import { RotateHint } from "./layout/RotateHint";
import { screenProps } from "./layout/screen.ts";
import { useScreen } from "./layout/useScreen.ts";
import { OutcomeScreen } from "./outcome/OutcomeScreen";
import { PlaybackControls } from "./playback/PlaybackControls";
import { usePlayback } from "./playback/usePlayback.ts";
import { ReplayContext } from "./ReplayContext.ts";
import { CurrentEvent } from "./review/Events";
import { ReviewDetail } from "./review/ReviewDetail";
import type { ScenarioClient } from "./reviewEntry.ts";
import { spotKey } from "./scenario/edit.ts";
import { ScenarioEditor } from "./scenario/ScenarioEditor";
import { useScenario } from "./scenario/useScenario.ts";
import { createTableElements } from "./table/tableElements.ts";
import { TableOverlay } from "./table/TableOverlay";
import { useTableRenderer } from "./table/useTableRenderer.ts";

import "./styles/index.css";

/**
 * 再生の画面。画面の形に合わせて、卓のまわりに部品を並べる。局と対局の結果の位置では、卓の上に結果の画面を重ねる。
 *
 * @param initialSeat 最初に見る席
 * @param client もしもの解析を頼む先。もしもを使えない画面では null
 * @param onShare 共有の画面を開く。共有できない画面では null
 */
export function Replay({
  game,
  initialSeat,
  client,
  onShare,
  back,
}: {
  game: Game;
  initialSeat: number;
  client: ScenarioClient | null;
  onShare: (() => void) | null;
  back: { readonly label: string; readonly leave: () => void };
}) {
  const { t } = useLanguage();
  const [elements] = useState(createTableElements);
  const screen = useScreen(elements.root);
  const sidebar = screen.style === "sidebar";
  const playback = usePlayback(game, initialSeat, sidebar);
  const scenario = useScenario(playback, client);
  const table = useTableRenderer(
    elements,
    playback,
    screen,
    scenario.table,
    scenario.editing !== null,
  );
  const share =
    onShare &&
    (() => {
      playback.dispatch({ type: "pause" });
      onShare();
    });
  const { stage } = playback.position;
  const portrait = screen.layout === "portrait";
  const selection = scenario.editing?.selection;
  return (
    <ReplayContext
      value={{ playback, scenario, screen, elements, back, share }}
    >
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
          {...screenProps(screen)}
        >
          <div className="em-app">
            <CurrentEvent />
            {!sidebar && <PlaybackControls />}
            {(portrait || sidebar) && <ReviewDetail />}
            <TableOverlay targets={table.targets} />
            {/* 編集の吹き出しは卓の外の層に浮かべ、手牌の上にある再生の操作より手前に出す。 */}
            {stage === "table" && !portrait && selection && (
              <ScenarioEditor key={spotKey(selection)} />
            )}
            {stage === "table" && portrait && <RotateHint />}
            {stage !== "table" && <OutcomeScreen />}
            {stage === "table" && table.failed && (
              <div className="render-error" role="alert">
                <p>{t("errors.renderer_failed")}</p>
                <button onClick={table.retry}>
                  <RefreshCw />
                  {t("replay.retryRenderer")}
                </button>
                <button onClick={back.leave}>{back.label}</button>
              </div>
            )}
          </div>
        </div>
      </div>
    </ReplayContext>
  );
}
