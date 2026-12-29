import { useDismiss } from "../../components/useDismiss";
import { useLayoutEffect, useRef, useState } from "react";
import { CircleAlert, Eye, LoaderCircle, RotateCcw } from "lucide-react";
import { errorKey, type MessageKey } from "../../language/catalog";
import { seatName } from "../../language/format";
import { useLanguage } from "../../language/LanguageProvider";
import {
  DoraEditor,
  HandEditor,
  NukiEditor,
  RiverEditor,
  ScoreEditor,
  SticksEditor,
} from "./ScenarioEditors";
import { targetKey } from "./scenario/scenario.ts";
import type { Scenario, ScenarioStatus } from "./scenario/useScenario.ts";
import type { TableElements } from "./tableElements.ts";
import type { Playback } from "./usePlayback.ts";

const ANALYSE_KEYS: Record<ScenarioStatus, MessageKey> = {
  idle: "scenario.analyse",
  ready: "scenario.analyse",
  error: "scenario.analyse",
  loading: "scenario.analysing",
  done: "scenario.analysed",
  stale: "scenario.reanalyse",
};
/** 吹き出しと押した所との間隔（px）。 */
const EDITOR_GAP = 12;
/** 吹き出しと卓の縁との最小の間隔（px）。 */
const EDITOR_MARGIN = 8;

/** 右上に置くもしもの操作。エラーは見出しの下に表示する。 */
export function ScenarioControls({
  elements,
  scenario,
  playback,
}: {
  elements: TableElements;
  scenario: Scenario;
  playback: Playback;
}) {
  const { t } = useLanguage();
  const { decision, changes, status } = scenario;
  const viewer = seatName(playback.seat, playback.round, t);
  const error = decision !== null && scenario.error !== null;
  const failure = errorKey(scenario.error);
  const addingKita = changes.some(
    (change) => change.kind === "nuki" && change.to > change.from,
  );
  const state =
    decision === null
      ? t("scenario.noTurn", { seat: viewer })
      : error
        ? t(failure === "errors.invalid_edit" && addingKita && !scenario.errorFromCall
            ? "scenario.kitaEditFailed"
            : failure)
        : changes.length === 0
          ? t("scenario.noChanges")
          : t("scenario.changeCount", { count: changes.length });
  const original = scenario.board === "original";
  return (
    <section
      className="em-scenario-panel"
      ref={elements.panel}
      aria-label={t("scenario.title")}
    >
      <div className="em-scenario-head">
        <strong>{t("scenario.title")}</strong>
        {!error && (
          <span className="em-scenario-state" title={state} role="status">
            {state}
          </span>
        )}
      </div>
      {error && (
        <div className="em-scenario-error" role="alert">
          <CircleAlert aria-hidden="true" />
          <span>{state}</span>
        </div>
      )}
      <div className="em-scenario-actions">
        <button
          className="em-scenario-analyse"
          disabled={
            decision === null ||
            status === "idle" ||
            status === "loading" ||
            status === "done"
          }
          onClick={scenario.analyse}
        >
          {status === "loading" && (
            <LoaderCircle className="spin" aria-hidden="true" />
          )}
          {t(ANALYSE_KEYS[status])}
        </button>
        <button
          className="em-scenario-icon"
          aria-label={t("scenario.showOriginal")}
          title={t("scenario.showOriginal")}
          aria-pressed={original}
          disabled={changes.length === 0}
          onClick={() => scenario.showBoard(original ? "edited" : "original")}
        >
          <Eye aria-hidden="true" />
        </button>
        <button
          className="em-scenario-icon"
          aria-label={t("scenario.resetAll")}
          title={t("scenario.resetAll")}
          disabled={changes.length === 0}
          onClick={scenario.revertAll}
        >
          <RotateCcw aria-hidden="true" />
        </button>
      </div>
    </section>
  );
}

/**
 * 選んだ所を編集する吹き出し。横長の画面では、押した所のそばに浮かべ、ほかの欄は動かさない。
 * 縦長の画面では、卓の下の一覧の場所に置く。吹き出しの外を押すか Esc を押すと閉じる。
 */
export function ScenarioEditor({
  scenario,
  playback,
  floating,
}: {
  scenario: Scenario;
  playback: Playback;
  floating: boolean;
}) {
  const target = scenario.selection!;
  const key = targetKey(target);
  const element = useRef<HTMLElement>(null);
  const [place, setPlace] = useState<{ left: number; top: number } | null>(
    null,
  );
  const { select } = scenario;
  // 手牌は横一列に並ぶので、手牌の吹き出しは上に置く。ほかの吹き出しは右に置き、入らなければ左に置く。どれも画面からはみ出させない。
  useLayoutEffect(() => {
    if (!floating) return;
    const editor = element.current!;
    const frame = editor.offsetParent as HTMLElement;
    const anchor = frame.querySelector(`[data-scenario-key="${key}"]`);
    if (!anchor) return;
    const host = frame.getBoundingClientRect();
    const a = anchor.getBoundingClientRect();
    const width = editor.offsetWidth,
      height = editor.offsetHeight;
    const clamp = (value: number, size: number, limit: number) =>
      Math.max(EDITOR_MARGIN, Math.min(limit - size - EDITOR_MARGIN, value));
    let left: number, top: number;
    if (target.kind === "hand") {
      left = clamp(
        a.left - host.left + a.width / 2 - width / 2,
        width,
        host.width,
      );
      top = clamp(a.top - host.top - EDITOR_GAP - height, height, host.height);
    } else {
      const right = a.right - host.left + EDITOR_GAP;
      left =
        right + width <= host.width - EDITOR_MARGIN
          ? right
          : Math.max(EDITOR_MARGIN, a.left - host.left - EDITOR_GAP - width);
      top = clamp(
        a.top - host.top + a.height / 2 - height / 2,
        height,
        host.height,
      );
    }
    if (place?.left !== left || place?.top !== top) setPlace({ left, top });
  });
  const closeEditor = () => select(null);
  useDismiss(
    true,
    (node) =>
      Boolean(
        element.current?.contains(node) || node.closest("[data-scenario-key]"),
      ),
    closeEditor,
    closeEditor,
  );
  const props = { scenario, playback };
  return (
    <section
      ref={element}
      className="em-scenario-editor"
      data-floating={floating}
      data-placed={!floating || place !== null}
      style={
        floating && place ? { left: place.left, top: place.top } : undefined
      }
    >
      {target.kind === "river" ? (
        <RiverEditor target={target} {...props} />
      ) : target.kind === "dora" ? (
        <DoraEditor target={target} {...props} />
      ) : target.kind === "hand" ? (
        <HandEditor target={target} {...props} />
      ) : target.kind === "score" ? (
        <ScoreEditor target={target} {...props} />
      ) : target.kind === "nuki" ? (
        <NukiEditor target={target} {...props} />
      ) : (
        <SticksEditor target={target} {...props} />
      )}
    </section>
  );
}
