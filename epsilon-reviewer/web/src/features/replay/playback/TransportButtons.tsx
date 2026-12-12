import { ChevronLeft, ChevronRight, Pause, Play } from "lucide-react";
import { useLanguage } from "../../../language/LanguageProvider";
import type { TableElements } from "../table/tableElements.ts";
import type { Playback } from "./usePlayback.ts";

/**
 * 1 つ戻る、再生と一時停止、1 つ進むボタン。
 *
 * @param onAct 再生のボタンを押したときに、その動きの前に呼ぶ
 */
export function TransportButtons({
  elements,
  playback,
  onAct,
}: {
  elements: TableElements;
  playback: Playback;
  onAct: () => void;
}) {
  const { t } = useLanguage();
  const { playing, canPrevious, canNext, canPlay } = playback;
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
    </div>
  );
}
