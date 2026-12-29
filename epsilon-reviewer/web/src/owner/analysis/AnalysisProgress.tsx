import { ApiError } from "@epsilon-reviewer/protocol/errors";
import type {
  JobSnapshot,
  JobStatus,
  ModelInfo,
  RecordSummary,
} from "@epsilon-reviewer/protocol/model";
import type { ResultDocument } from "@epsilon-reviewer/protocol/result";
import { RefreshCw } from "lucide-react";
import { useEffect, useState } from "react";
import { client } from "../../client/platform";
import type { MessageKey } from "../../language/catalog.ts";
import { errorText, modelLabel } from "../../language/format.ts";
import { useLanguage } from "../../language/useLanguage";
import { useResource } from "../../ui/useResource.ts";
import { useTask } from "../../ui/useTask.ts";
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
 * 解析の進み具合の画面。完了したら、解析結果の文書を onComplete に渡す。始めの画面へ戻れるのは、解析が結果を残さずに
 * 終わったときだけ。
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
  const result = useResource(
    (signal) => followJob(client.send, jobId, setJob, signal),
    [jobId],
  );
  const cancellation = useTask();
  const [cancelled, setCancelled] = useState(false);
  useEffect(() => {
    if (result.status === "ready" && result.value) onComplete(result.value);
  }, [result.status]);

  const cancel = () =>
    cancellation.run(
      () => client.send("cancelJob", { jobId }),
      () => {
        setCancelled(true);
        result.reload();
      },
    );
  const refresh = () => {
    cancellation.clearError();
    result.reload();
  };
  const cancelling = cancelled || cancellation.busy;
  const error = result.status === "error" ? result.error : cancellation.error;
  const missing = error instanceof ApiError && error.code === "job_not_found";
  const ended =
    missing || job.status === "failed" || job.status === "cancelled";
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
          <button className="button" disabled={cancelling} onClick={cancel}>
            {t(cancelling ? "progress.cancelPending" : "progress.cancel")}
          </button>
        )}
      </div>
    </section>
  );
}
