import { RefreshCw } from "lucide-react";
import type {
  ImportedRecord,
  JobStatus,
  ModelInfo,
} from "@epsilon-reviewer/protocol/model";
import type { ResultDocument } from "@epsilon-reviewer/protocol/result";
import { errorKey, type MessageKey } from "../../language/catalog";
import { modelLabel, sourceLabel } from "../../language/format";
import { useLanguage } from "../../language/LanguageProvider";
import { jobEnded } from "./jobEnd.ts";
import { useAnalysisJob } from "./useAnalysisJob";

const STATUS_KEYS = {
  queued: "progress.queued",
  running: "progress.running",
  saving: "progress.saving",
  completed: "progress.saved",
  failed: "progress.failure",
  cancelled: "progress.cancellation",
} as const satisfies Record<JobStatus, MessageKey>;

/**
 * 解析の進み具合の画面。解析する人数は、牌譜の人数で出す。最初の画面へ戻れるのは、解析が結果を出さずに終わったとき
 * （失敗・取り消し・ジョブが無い）だけ。
 */
export function AnalysisProgress({
  jobId,
  record,
  model,
  onComplete,
  onBack,
}: {
  jobId: string;
  record: ImportedRecord;
  model: ModelInfo;
  onComplete: (document: ResultDocument) => void;
  onBack: () => void;
}) {
  const { t } = useLanguage();
  const { job, error, cancelling, cancel, refresh } = useAnalysisJob(
    jobId,
    onComplete,
  );
  const ended = jobEnded(job.status, error);
  const players = { count: record.record.names.length };
  const title: MessageKey =
    error !== null
      ? "progress.disconnected"
      : job.status === "failed"
        ? "progress.failed"
        : job.status === "cancelled"
          ? "progress.cancelled"
          : job.status === "saving"
            ? "progress.saving"
            : "progress.analysing";
  return (
    <section className="content-card progress-card">
      <span className="eyebrow">{modelLabel(model)}</span>
      <h2>{t(title, players)}</h2>
      <p>{sourceLabel(record.record.source, t)}</p>
      <progress
        value={job.progress}
        max="100"
        aria-label={t("progress.label")}
      />
      <div className="progress-caption">
        <span>{t(STATUS_KEYS[job.status], players)}</span>
        <strong>
          {t("progress.percent", { percent: Math.round(job.progress) })}
        </strong>
      </div>
      {job.error && (
        <p className="error" role="alert">
          {t(errorKey(job.error))}
        </p>
      )}
      {error !== null && (
        <div className="job-connection-error" role="alert">
          <p>{t(errorKey(error))}</p>
          <p>{t("progress.reconnectHint")}</p>
          <button className="button secondary" onClick={refresh}>
            <RefreshCw />
            {t("progress.refresh")}
          </button>
        </div>
      )}
      <div className="progress-actions">
        {ended ? (
          <button className="button" onClick={onBack}>
            {t("common.back")}
          </button>
        ) : (
          <button
            className="button"
            disabled={cancelling}
            onClick={() => void cancel()}
          >
            {t(cancelling ? "progress.cancelPending" : "progress.cancel")}
          </button>
        )}
      </div>
    </section>
  );
}
