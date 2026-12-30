import { ArrowLeft, ArrowRight, RotateCcw, Share2 } from "lucide-react";
import { useLayoutEffect, useMemo, useRef } from "react";
import type { MessageKey } from "../../language/catalog";
import { roundName } from "../../language/format";
import { useLanguage } from "../../language/useLanguage";
import {
  summarizeRound,
  winMethod,
  type DrawKind,
} from "../document/outcome.ts";
import type { Round } from "../document/types.ts";
import { useReplay } from "../ReplayContext.ts";
import { FinalRanking } from "./FinalRanking";
import { RoundResult } from "./RoundResult";

const DRAW_TITLES = {
  exhaustive: "event.ryukyoku",
  abortive: "outcome.abortiveDraw",
  nagashi: "outcome.nagashiMangan",
} as const satisfies Record<DrawKind, MessageKey>;

/**
 * 局の精算（和了の手と点数の増減）か、対局の結果（順位）を見せる画面。出たときと別の結果へ移ったときは、見出しへフォーカス
 * を移す。結果の画面の間も使える再生の操作で移り、その操作がまだ押せるときは、フォーカスをその操作に残す。
 */
export function OutcomeScreen() {
  const { t } = useLanguage();
  const { playback, elements, back, share } = useReplay();
  const { game, position, round, table, controlsOnResults, move, dispatch } =
    playback;
  const heading = useRef<HTMLHeadingElement>(null);
  const content = useRef<HTMLDivElement>(null);
  const summary = useMemo(
    () =>
      position.stage === "match-result"
        ? null
        : summarizeRound(round.tables[0]!, table, position.outcomes),
    [position, round, table],
  );
  useLayoutEffect(() => {
    const focused = document.activeElement;
    const operating =
      controlsOnResults &&
      focused !== null &&
      !focused.matches(":disabled") &&
      elements.playback.current?.contains(focused);
    if (!operating) heading.current!.focus({ preventScroll: true });
    content.current!.scrollTop = 0;
  }, [position]);

  const roundLabel = (entry: Round) =>
    entry.honba === 0
      ? roundName(entry, t)
      : t("outcome.roundHonba", {
          round: roundName(entry, t),
          honba: t("replay.honbaCount", { count: entry.honba }),
        });
  const title = () => {
    if (!summary) return t("outcome.matchTitle");
    const { wins, draw } = summary;
    if (draw) return t(DRAW_TITLES[draw]);
    return wins.length === 1
      ? t(`outcome.${winMethod(wins[0]!)}`)
      : t("outcome.multipleRon", { count: wins.length });
  };
  const next = game.rounds[position.round + 1];
  return (
    <section
      className="em-outcome"
      data-outcome={summary ? "round" : "match"}
      data-winners={summary?.wins.length}
      aria-labelledby="outcome-title"
    >
      <div className="em-outcome-panel">
        <header className="em-outcome-header">
          <p>{summary ? roundLabel(round) : t("outcome.finalScores")}</p>
          <h1 id="outcome-title" ref={heading} tabIndex={-1}>
            {title()}
          </h1>
        </header>
        <div className="em-outcome-scroll" ref={content}>
          {summary ? <RoundResult summary={summary} /> : <FinalRanking />}
        </div>
        <footer className="em-outcome-footer">
          <button className="em-outcome-back" onClick={() => move(-1)}>
            <ArrowLeft />
            <span>
              {t(summary ? "outcome.backToTable" : "outcome.backToSettlement")}
            </span>
          </button>
          {summary ? (
            <button className="em-outcome-primary" onClick={() => move(1)}>
              <span>
                {t(next ? "outcome.nextRound" : "outcome.toMatchResult")}
                {next && <small>{roundLabel(next)}</small>}
              </span>
              <ArrowRight />
            </button>
          ) : (
            <div className="em-outcome-final-actions">
              {share && (
                <button onClick={share}>
                  <Share2 />
                  <span>{t("share.title")}</span>
                </button>
              )}
              <button onClick={() => dispatch({ type: "go", index: 0 })}>
                <RotateCcw />
                <span>{t("outcome.replayFromStart")}</span>
              </button>
              <button className="em-outcome-primary" onClick={back.leave}>
                {back.label}
                <ArrowRight />
              </button>
            </div>
          )}
        </footer>
      </div>
    </section>
  );
}
