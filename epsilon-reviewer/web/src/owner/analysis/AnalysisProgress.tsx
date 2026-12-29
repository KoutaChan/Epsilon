import { ApiError } from "@epsilon-reviewer/protocol/errors";
import {
  jobFinished,
  type JobSnapshot,
  type JobStatus,
  type ModelInfo,
  type RecordSummary,
} from "@epsilon-reviewer/protocol/model";
import type { ResultDocument } from "@epsilon-reviewer/protocol/result";
import { RefreshCw } from "lucide-react";
import { useEffect, useState } from "react";
import { client } from "../../client/platform";
import type { MessageKey } from "../../language/catalog.ts";
import { errorText, modelLabel } from "../../language/format.ts";
import { useLanguage } from "../../language/useLanguage";
import { useResource } from "../../ui/useResource.ts";
import { followJob } from "./followJob.ts";

/** 始めた解析。 */
export interface Analysis {
  readonly jobId: string;
  readonly model: ModelInfo;
  readonly record: RecordSummary;
  /** 解析結果で最初に見る席。 */
  readonly seat: number;
}

const TITLES = {
  queued: "progress.analysing",
  running: "progress.analysing",
  saving: "progress.status.saving",
  completed: "progress.analysing",
  failed: "progress.failed",
  cancelled: "progress.cancelled",
} as const satisfies Record<JobStatus, MessageKey>;

/**
 * 解析の進み具合の画面。完了したら、解析結果の文書を onComplete に渡す。解析が終わっているか、もう無ければ、始めの画面へ
 * 戻れる。
 */
export function AnalysisProgress({
  analysis: { jobId, model, record },
  onComplete,
  onBack,
}: {
  analysis: Analysis;
  onComplete: (document: ResultDocument) => void;
  onBack: () => void;
}) {
  const { t } = useLanguage();
  const [job, setJob] = useState<JobSnapshot>({
    jobId,
    status: "queued",
    progress: 0,
  });
  const [cancelling, setCancelling] = useState(false);
  const result = useResource(
    (signal) => followJob(client.send, jobId, cancelling, setJob, signal),
    [jobId, cancelling],
  );
  useEffect(() => {
    if (result.status === "ready" && result.value) onComplete(result.value);
  }, [result.status]);

  const error = result.status === "error" ? result.error : null;
  const missing = error instanceof ApiError && error.code === "job_not_found";
  const ended = missing || jobFinished(job.status);
  const players = { count: record.names.length };
  return (
    <section className="content-card progress-card">
      <span>{modelLabel(model)}</span>
      <h2>
        {t(
          error === null ? TITLES[job.status] : "progress.disconnected",
          players,
        )}
      </h2>
      <p>{t(`source.${record.source}`)}</p>
      <progress
        value={job.progress}
        max="100"
        aria-label={t("progress.label")}
      />
      <div className="progress-caption">
        <span>{t(`progress.status.${job.status}`, players)}</span>
        <strong>
          {t("progress.percent", { percent: Math.round(job.progress) })}
        </strong>
      </div>
      {job.error && (
        <p className="error" role="alert">
          {errorText(job.error, t)}
        </p>
      )}
      {error !== null && (
        <div className="job-connection-error" role="alert">
          <p className="error">{errorText(error, t)}</p>
          <p>{t("progress.reconnectHint")}</p>
          <button className="button secondary" onClick={result.reload}>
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
            onClick={() => setCancelling(true)}
          >
            {t(cancelling ? "progress.cancelPending" : "progress.cancel")}
          </button>
        )}
      </div>
    </section>
  );
}
