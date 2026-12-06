import { seatAt } from "./model/seats.ts";
import { useDismiss } from "../../components/useDismiss";
import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type MouseEvent,
} from "react";
import {
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronsLeft,
  ChevronsRight,
  Pause,
  Play,
  Split,
} from "lucide-react";
import { roundName, seatName } from "../../language/format";
import type { MessageKey } from "../../language/catalog";
import { useLanguage } from "../../language/LanguageProvider";
import type { DecisionMark } from "./model/decisionMarks.ts";
import { OptionsMenu } from "./OptionsMenu";
import { usePlayerNames } from "./playerNames.tsx";
import type { Scenario } from "./scenario/useScenario.ts";
import type { TableElements } from "./tableElements.ts";
import type { DecisionJumps } from "./useDecisionJumps.ts";
import type { Playback } from "./usePlayback.ts";
import { usePlaybackInput } from "./usePlaybackInput.ts";

type Menu = "round" | "seat" | "options";

/** 悪手・不一致への移動のボタン。並びは画面の左上から。 */
const JUMPS: readonly {
  readonly key: keyof DecisionJumps;
  readonly label: MessageKey;
  readonly forward: boolean;
}[] = [
  { key: "previousBadMove", label: "replay.previousBadMove", forward: false },
  { key: "nextBadMove", label: "replay.nextBadMove", forward: true },
  { key: "previousMismatch", label: "replay.previousMismatch", forward: false },
  { key: "nextMismatch", label: "replay.nextMismatch", forward: true },
];

/**
 * 再生の操作バー。局・視点・設定の 3 つのメニューと、戻る・再生・進む・もしものボタンを並べる。jumps を渡すと、
 * 見ている席の前後の悪手と、AI の最善と違う判断へ移るボタンも並べる。
 */
export function PlaybackControls({
  elements,
  playback,
  scenario,
  jumps,
  onBack,
  backLabel,
  onShare,
}: {
  elements: TableElements;
  playback: Playback;
  scenario: Scenario;
  jumps: DecisionJumps | null;
  onBack: () => void;
  backLabel: string;
  onShare: (() => void) | null;
}) {
  const { t } = useLanguage();
  const names = usePlayerNames();
  const {
    model,
    round,
    snapshot,
    seat,
    playing,
    canPrevious,
    canNext,
    canPlay,
    stage,
    dispatch,
    move,
    togglePlay,
  } = playback;
  const [menu, setMenu] = useState<Menu | null>(null);
  // メニューを閉じたら、そのメニューを開いたボタンへフォーカスを戻す。
  const opener = useRef<HTMLElement | null>(null);
  const close = useCallback(() => {
    if (menu) opener.current?.focus();
    setMenu(null);
  }, [menu]);
  usePlaybackInput({
    surface: elements.root,
    playback,
    menuOpen: menu !== null,
    closeMenu: close,
  });
  const toggle = (target: Menu) => (event: MouseEvent<HTMLElement>) => {
    event.preventDefault();
    dispatch({ type: "pause" });
    opener.current = event.currentTarget;
    setMenu(menu === target ? null : target);
  };
  useDismiss(
    menu !== null,
    (node) => Boolean(elements.playback.current?.contains(node)),
    () => setMenu(null),
  );
  useEffect(() => {
    if (stage !== "table") setMenu(null);
  }, [stage]);
  // もしものボタンを押せないときは、押せない理由を出す。
  const scenarioReason =
    scenario.active || scenario.canStart
      ? undefined
      : scenario.available
        ? t("scenario.noTurn", { seat: seatName(seat, round, t) })
        : t("scenario.unavailableModel");
  const currentPlayer = snapshot.players[seat]!;
  const jump = (mark: DecisionMark) => {
    setMenu(null);
    dispatch({ type: "jump", ...mark });
  };
  return (
    <nav
      className="em-playback"
      ref={elements.playback}
      aria-label={t("replay.controls")}
      inert={stage !== "table"}
    >
      <details className="em-round-picker" open={menu === "round"}>
        <summary
          ref={elements.control}
          className="em-round-trigger"
          onClick={toggle("round")}
          aria-label={t("replay.chooseRound", { round: roundName(round, t) })}
        >
          <span className="em-round-label">{roundName(round, t, true)}</span>
          <ChevronDown />
        </summary>
        <div className="em-round-menu">
          {model.rounds.map((entry) => (
            <button
              key={entry.index}
              aria-pressed={entry.index === playback.roundIndex}
              onClick={() => {
                dispatch({ type: "round", index: entry.index });
                close();
              }}
            >
              <span>
                {entry.honba > 0
                  ? t("replay.roundHonba", {
                      round: roundName(entry, t),
                      honba: t("replay.honbaCount", { count: entry.honba }),
                    })
                  : roundName(entry, t)}
              </span>
              {entry.index === playback.roundIndex && <Check />}
            </button>
          ))}
        </div>
      </details>
      <details className="em-seat-picker" open={menu === "seat"}>
        <summary
          ref={elements.control}
          className="em-seat-trigger"
          onClick={toggle("seat")}
          aria-label={t("replay.chooseSeat", {
            seat: seatName(seat, round, t),
            name: names.name(currentPlayer.name, seat),
          })}
        >
          <span className="em-seat-label">{seatName(seat, round, t)}</span>
          <ChevronDown />
        </summary>
        <div className="em-seat-menu">
          {snapshot.players.map((_, offset) => {
            const player =
              snapshot.players[seatAt(round.dealer, offset, round.seats)]!;
            return (
              <button
                key={player.seat}
                aria-pressed={player.seat === seat}
                onClick={() => {
                  dispatch({ type: "seat", seat: player.seat });
                  close();
                }}
              >
                <span className="em-seat-option-wind">
                  {seatName(player.seat, round, t)}
                </span>
                <span className="em-seat-option-name">
                  {names.name(player.name, player.seat)}
                </span>
                {player.seat === seat && <Check />}
              </button>
            );
          })}
        </div>
      </details>
      {jumps && (
        <div className="em-review-jumps">
          {JUMPS.map(({ key, label, forward }) => {
            const mark = jumps[key];
            return (
              <button
                key={key}
                ref={elements.control}
                className="em-jump"
                disabled={mark === null}
                onClick={() => mark && jump(mark)}
              >
                {forward ? null : <ChevronsLeft aria-hidden="true" />}
                <span>{t(label)}</span>
                {forward ? <ChevronsRight aria-hidden="true" /> : null}
              </button>
            );
          })}
        </div>
      )}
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
            setMenu(null);
            togglePlay();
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
        <button
          ref={elements.control}
          className="em-icon em-scenario-toggle"
          aria-label={t("scenario.button")}
          aria-pressed={scenario.active}
          disabled={!scenario.active && !scenario.canStart}
          title={scenarioReason}
          onClick={() => {
            setMenu(null);
            scenario.toggle();
          }}
        >
          <Split />
          <span className="em-action-label">{t("scenario.button")}</span>
        </button>
      </div>
      <div className="em-playback-meta">
        <OptionsMenu
          elements={elements}
          playback={playback}
          open={menu === "options"}
          onToggle={toggle("options")}
          onClose={close}
          onBack={onBack}
          backLabel={backLabel}
          onShare={onShare}
        />
      </div>
    </nav>
  );
}
