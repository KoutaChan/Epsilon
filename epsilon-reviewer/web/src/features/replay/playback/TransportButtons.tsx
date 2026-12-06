import { ChevronLeft, ChevronRight, Pause, Play, Split } from "lucide-react";
import { seatName } from "../../../language/format";
import { useLanguage } from "../../../language/LanguageProvider";
import type { Scenario } from "../scenario/useScenario.ts";
import type { TableElements } from "../table/tableElements.ts";
import type { Playback } from "./usePlayback.ts";

/**
 * 1 つ戻る、再生と一時停止、1 つ進む、もしものボタン。もしものボタンを押せないときは、押せない理由を title に出す。
 *
 * @param onAct 再生ともしものボタンを押したときに、その動きの前に呼ぶ
 */
export function TransportButtons({
  elements,
  playback,
  scenario,
  onAct,
}: {
  elements: TableElements;
  playback: Playback;
  scenario: Scenario;
  onAct: () => void;
}) {
  const { t } = useLanguage();
  const { round, seat, playing, canPrevious, canNext, canPlay } = playback;
  const scenarioReason =
    scenario.active || scenario.canStart
      ? undefined
      : scenario.available
        ? t("scenario.noTurn", { seat: seatName(seat, round, t) })
        : t("scenario.unavailableModel");
  return (
    <div className="em-transport">
      <button
        ref={elements.control}
        className="em-icon"
        data-step="-1"
        aria-label={t("replay.previous")}
        disabled={!canPrevious}
        onClick={() => playback.move(-1)}
      >
        <ChevronLeft />
        <span className="em-action-label">{t("common.back")}</span>
      </button>
      <button
        ref={elements.control}
        className="em-icon em-play"
        aria-label={t(playing ? "replay.pause" : "replay.play")}
        disabled={!canPlay && !playing}
        onClick={() => {
          onAct();
          playback.togglePlay();
        }}
      >
        {playing ? <Pause /> : <Play />}
      </button>
      <button
        ref={elements.control}
        className="em-icon"
        data-step="1"
        aria-label={t("replay.next")}
        disabled={!canNext}
        onClick={() => playback.move(1)}
      >
        <span className="em-action-label">{t("replay.forward")}</span>
        <ChevronRight />
      </button>
      <button
        ref={elements.control}
        className="em-icon em-scenario-toggle"
        aria-label={t("scenario.button")}
        aria-pressed={scenario.active}
        disabled={!scenario.active && !scenario.canStart}
        title={scenarioReason}
        onClick={() => {
          onAct();
          scenario.toggle();
        }}
      >
        <Split />
        <span className="em-action-label">{t("scenario.button")}</span>
      </button>
    </div>
  );
}
