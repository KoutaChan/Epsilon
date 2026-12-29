import {
  ChevronLeft,
  ChevronRight,
  ChevronsLeft,
  ChevronsRight,
  Pause,
  Play,
} from "lucide-react";
import type { MessageKey } from "../../language/catalog";
import { useLanguage } from "../../language/useLanguage";
import type { Judgement } from "../document/judgement.ts";
import { useReplay } from "../ReplayContext.ts";
import { OptionsMenu } from "./OptionsMenu";
import { RoundPicker, SeatPicker } from "./Pickers";
import { usePlaybackMenu } from "./usePlaybackMenu.ts";

/** 再生の操作バー。局・視点・設定のメニューと、戻る・再生・進むのボタンを並べる。 */
export function PlaybackControls() {
  const { t } = useLanguage();
  const { playback, screen, elements } = useReplay();
  const menu = usePlaybackMenu();
  return (
    <nav
      className="em-playback"
      ref={elements.playback}
      aria-label={t("replay.controls")}
      inert={playback.position.stage !== "table" && !playback.controlsOnResults}
    >
      <RoundPicker menu={menu} />
      <SeatPicker menu={menu} />
      {screen.style === "sidebar" && <JumpButtons onJump={menu.dismiss} />}
      <TransportButtons onToggle={menu.dismiss} />
      <div className="em-playback-meta">
        <OptionsMenu menu={menu} />
      </div>
    </nav>
  );
}

function TransportButtons({ onToggle }: { onToggle: () => void }) {
  const { t } = useLanguage();
  const { playback, elements } = useReplay();
  const { playing, canPrevious, canNext, canPlay, move } = playback;
  return (
    <div className="em-transport">
      <button
        ref={elements.control}
        className="em-icon"
        data-step="-1"
        aria-label={t("replay.previous")}
        disabled={!canPrevious}
        onClick={() => move(-1)}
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
          onToggle();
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
        onClick={() => move(1)}
      >
        <span className="em-action-label">{t("replay.forward")}</span>
        <ChevronRight />
      </button>
    </div>
  );
}

interface Jump {
  readonly label: MessageKey;
  readonly forward: boolean;
  lands(judgement: Judgement): boolean;
}

const badMove = ({ badMove }: Judgement) => badMove;
const mismatch = ({ matched }: Judgement) => !matched;
const JUMPS: readonly Jump[] = [
  { label: "replay.previousBadMove", forward: false, lands: badMove },
  { label: "replay.nextBadMove", forward: true, lands: badMove },
  { label: "replay.previousMismatch", forward: false, lands: mismatch },
  { label: "replay.nextMismatch", forward: true, lands: mismatch },
];

/** 見ている席の、今の位置の前後でいちばん近い悪手と、AI の最善と違う判断へ移るボタン。 */
function JumpButtons({ onJump }: { onJump: () => void }) {
  const { t } = useLanguage();
  const { playback, elements } = useReplay();
  const { judgements, index, seat, dispatch } = playback;
  const own = judgements.filter((judgement) => judgement.seat === seat);
  return (
    <div className="em-review-jumps">
      {JUMPS.map(({ label, forward, lands }) => {
        const target = forward
          ? own.find((entry) => entry.position > index && lands(entry))
          : own.findLast((entry) => entry.position < index && lands(entry));
        return (
          <button
            key={label}
            ref={elements.control}
            className="em-jump"
            disabled={!target}
            onClick={() => {
              onJump();
              dispatch({ type: "go", index: target!.position });
            }}
          >
            {!forward && <ChevronsLeft aria-hidden="true" />}
            <span>{t(label)}</span>
            {forward && <ChevronsRight aria-hidden="true" />}
          </button>
        );
      })}
    </div>
  );
}
