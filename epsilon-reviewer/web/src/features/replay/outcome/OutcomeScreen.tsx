import { ArrowLeft, ArrowRight, RotateCcw, Share2 } from "lucide-react";
import { useLayoutEffect, useRef } from "react";
import type { MessageKey } from "../../../language/catalog";
import { roundName } from "../../../language/format";
import { useLanguage } from "../../../language/LanguageProvider";
import {
  collectWinningHands,
  rankFinalPlayers,
  roundScoreChanges,
  summarizeDraw,
  type DrawSummary,
} from "../model/outcomeSummary.ts";
import type { ReplayRound } from "../model/types.ts";
import { usePlayerNames } from "../names/playerNames.tsx";
import type { Playback } from "../playback/usePlayback.ts";
import type { TableElements } from "../table/tableElements.ts";
import { RoundScores } from "./RoundScores";
import { WinningHandArticle } from "./WinningHand";

const DRAW_TITLES = {
  exhaustive: "event.ryukyoku",
  abortive: "outcome.abortiveDraw",
  nagashi: "outcome.nagashiMangan",
} as const satisfies Record<DrawSummary["kind"], MessageKey>;

/**
 * 局の精算（和了の手・点数の増減）と、対局の結果（順位）を見せる画面。出たときと別の結果へ移ったときは、見出しへ
 * フォーカスを移す。結果の画面の間も使える再生の操作で移り、その操作がまだ押せるときは、フォーカスをその操作に残す。
 */
export function OutcomeScreen({
  elements,
  playback,
  onBack,
  backLabel,
  onShare,
}: {
  elements: TableElements;
  playback: Playback;
  onBack: () => void;
  backLabel: string;
  onShare: (() => void) | null;
}) {
  const { t, locale } = useLanguage();
  const names = usePlayerNames();
  const {
    model,
    stage,
    round,
    snapshot,
    nextRound,
    outcomeEvents,
    move,
    dispatch,
  } = playback;
  const heading = useRef<HTMLHeadingElement>(null);
  const content = useRef<HTMLDivElement>(null);
  const isMatch = stage === "match-result";
  const scoreTitle = t("outcome.finalScores");
  const winners = collectWinningHands(outcomeEvents);
  const draw =
    isMatch || winners.length > 0
      ? null
      : summarizeDraw(playback.roundStart, snapshot);
  const number = (value: number) => value.toLocaleString(locale);
  const name = (seat: number) => names.name(snapshot.players[seat]!.name, seat);
  const roundLabel = (entry: ReplayRound) =>
    entry.honba
      ? t("outcome.roundHonba", {
          round: roundName(entry, t),
          honba: t("replay.honbaCount", { count: entry.honba }),
        })
      : roundName(entry, t);
  const title = isMatch
    ? t("outcome.matchTitle")
    : draw
      ? t(DRAW_TITLES[draw.kind])
      : winners.length === 1
        ? t(`outcome.${winners[0]!.method}`)
        : t("outcome.multipleRon", { count: winners.length });
  useLayoutEffect(() => {
    const focused = document.activeElement;
    const inControls =
      playback.controlsOnResults &&
      focused !== null &&
      !focused.matches(":disabled") &&
      Boolean(elements.playback.current?.contains(focused));
    if (!inControls) heading.current!.focus({ preventScroll: true });
    content.current!.scrollTop = 0;
  }, [stage, round.index]);
  return (
    <section
      className="em-outcome"
      data-outcome={isMatch ? "match" : "round"}
      data-result={isMatch ? undefined : draw ? "draw" : winners[0]!.method}
      data-winners={isMatch ? undefined : winners.length}
      aria-labelledby="outcome-title"
    >
      <div className="em-outcome-panel">
        <header className="em-outcome-header">
          <p>{isMatch ? scoreTitle : roundLabel(round)}</p>
          <h1 id="outcome-title" ref={heading} tabIndex={-1}>
            {title}
          </h1>
        </header>
        <div className="em-outcome-scroll" ref={content}>
          {isMatch ? (
            <ol className="em-final-ranking" aria-label={scoreTitle}>
              {rankFinalPlayers(snapshot.players, model.record.finalScores).map(
                ({ player, score, rank }) => (
                  <li
                    key={player.seat}
                    data-rank={rank}
                    data-perspective={player.seat === playback.seat}
                  >
                    <span
                      className="em-final-rank"
                      aria-label={t("outcome.rank", { rank })}
                    >
                      {rank}
                    </span>
                    <span className="em-final-name">
                      {names.name(player.name, player.seat)}
                      {player.seat === playback.seat && (
                        <small>{t("outcome.perspective")}</small>
                      )}
                    </span>
                    <strong>
                      {number(score)}
                      <small>{t("outcome.points")}</small>
                    </strong>
                  </li>
                ),
              )}
            </ol>
          ) : (
            <div className="em-round-outcome">
              {winners.length > 0 && (
                <div className="em-wins">
                  {winners.map((winner) => (
                    <WinningHandArticle
                      key={winner.player.seat}
                      winner={winner}
                      round={round}
                      dora={snapshot.dora}
                      name={name}
                    />
                  ))}
                </div>
              )}
              <RoundScores
                round={round}
                snapshot={snapshot}
                changes={roundScoreChanges(playback.roundStart, snapshot)}
                winners={winners}
                draw={draw}
                name={name}
              />
            </div>
          )}
        </div>
        <footer className="em-outcome-footer">
          <button className="em-outcome-back" onClick={() => move(-1)}>
            <ArrowLeft />
            <span>
              {t(isMatch ? "outcome.backToSettlement" : "outcome.backToTable")}
            </span>
          </button>
          {isMatch ? (
            <div className="em-outcome-final-actions">
              {onShare && (
                <button onClick={onShare}>
                  <Share2 />
                  <span>{t("share.title")}</span>
                </button>
              )}
              <button onClick={() => dispatch({ type: "round", index: 0 })}>
                <RotateCcw />
                <span>{t("outcome.replayFromStart")}</span>
              </button>
              <button className="em-outcome-primary" onClick={onBack}>
                {backLabel}
                <ArrowRight />
              </button>
            </div>
          ) : (
            <button className="em-outcome-primary" onClick={() => move(1)}>
              <span>
                {t(nextRound ? "outcome.nextRound" : "outcome.toMatchResult")}
                {nextRound && <small>{roundLabel(nextRound)}</small>}
              </span>
              <ArrowRight />
            </button>
          )}
        </footer>
      </div>
    </section>
  );
}
