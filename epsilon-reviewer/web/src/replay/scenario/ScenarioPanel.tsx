import { ApiError } from "@epsilon-reviewer/protocol/errors";
import { CircleAlert, Eye, LoaderCircle, RotateCcw } from "lucide-react";
import type { MessageKey } from "../../language/catalog.ts";
import { errorText, seatName } from "../../language/format.ts";
import { useLanguage } from "../../language/useLanguage";
import { useReplay } from "../ReplayContext.ts";
import type { ScenarioStatus } from "./useScenario.ts";

const ANALYSE: Readonly<Record<ScenarioStatus, MessageKey>> = {
  idle: "scenario.analyse",
  ready: "scenario.analyse",
  error: "scenario.analyse",
  loading: "scenario.analysing",
  done: "scenario.analysed",
  stale: "scenario.reanalyse",
};
/** 解析を頼める状態。 */
const ANALYSABLE: readonly ScenarioStatus[] = ["ready", "stale", "error"];

/**
 * もしもの操作。変更の数と、解析する・元の局面を表示・すべて元に戻すのボタンを出す。卓の右上に置く形では、名札が欄を避け
 * られるように、失敗の文を足すときのほかは大きさを変えない。
 */
export function ScenarioPanel() {
  const { t } = useLanguage();
  const { playback, scenario, screen, elements } = useReplay();
  const { status, changed, failure, original, hasDecision } = scenario;
  const state = !hasDecision
    ? t("scenario.noTurn", {
        seat: seatName(playback.seat, playback.round, t),
      })
    : changed.size === 0
      ? t("scenario.noChanges")
      : t("scenario.changeCount", { count: changed.size });
  return (
    <section
      className="em-scenario-panel"
      data-place={screen.scenario}
      ref={elements.panel}
      aria-label={t("scenario.title")}
    >
      <div className="em-scenario-head">
        <strong>{t("scenario.title")}</strong>
        <span className="em-scenario-state" title={state} role="status">
          {state}
        </span>
      </div>
      <div className="em-scenario-actions">
        <button
          className="em-scenario-analyse"
          disabled={!ANALYSABLE.includes(status)}
          onClick={scenario.analyse}
        >
          {status === "loading" && (
            <LoaderCircle className="spin" aria-hidden="true" />
          )}
          {t(ANALYSE[status])}
        </button>
        <button
          className="em-scenario-icon"
          aria-label={t("scenario.showOriginal")}
          title={t("scenario.showOriginal")}
          aria-pressed={original}
          disabled={changed.size === 0}
          onClick={scenario.toggleOriginal}
        >
          <Eye aria-hidden="true" />
        </button>
        <button
          className="em-scenario-icon"
          aria-label={t("scenario.resetAll")}
          title={t("scenario.resetAll")}
          disabled={changed.size === 0}
          onClick={scenario.revertAll}
        >
          <RotateCcw aria-hidden="true" />
        </button>
      </div>
      {failure && <Failure {...failure} />}
    </section>
  );
}

/** 解析できなかった理由。北抜きを増やした局面を断られたときは、確かめる所を添える。 */
function Failure({ error, addsKita }: { error: unknown; addsKita: boolean }) {
  const { t } = useLanguage();
  const refused = error instanceof ApiError && error.code === "invalid_edit";
  return (
    <p className="em-scenario-error" role="alert">
      <CircleAlert aria-hidden="true" />
      {addsKita && refused ? t("scenario.kitaEditFailed") : errorText(error, t)}
    </p>
  );
}
