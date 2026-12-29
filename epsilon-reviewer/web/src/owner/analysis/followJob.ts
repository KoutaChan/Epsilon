import { JOB_POLL_INTERVAL_MS } from "@epsilon-reviewer/protocol/commands";
import {
  jobFinished,
  type JobSnapshot,
} from "@epsilon-reviewer/protocol/model";
import type { ResultDocument } from "@epsilon-reviewer/protocol/result";
import type { Send } from "../../client/send.ts";

/**
 * 解析のジョブの進み具合を、終わるまで繰り返し聞く。完了したら解析結果の文書を読んで返し、失敗か取り消しで終わったら
 * null を返す。
 *
 * @param cancel 始めに中止を頼むか。間に合わずに完了したら、解析結果の文書を返す
 * @param report 聞いた進み具合を受け取る
 */
export async function followJob(
  send: Send,
  jobId: string,
  cancel: boolean,
  report: (job: JobSnapshot) => void,
  signal: AbortSignal,
): Promise<ResultDocument | null> {
  for (let asked = cancel; ; asked = false) {
    const command = asked ? "cancelJob" : "job";
    const job = await send(command, { jobId }, { signal });
    report(job);
    if (job.status === "completed")
      return send("result", { resultId: job.resultId! }, { signal });
    if (jobFinished(job.status)) return null;
    await new Promise((next) => setTimeout(next, JOB_POLL_INTERVAL_MS));
  }
}
