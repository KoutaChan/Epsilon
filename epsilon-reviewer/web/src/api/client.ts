import { RECORD_SIZE_LIMIT } from "@epsilon-reviewer/protocol/commands";
import type {
  AnalysisStarted,
  HistoryList,
  ImportedRecord,
  JobSnapshot,
  ModelCatalog,
  ModelKey,
  ShareLink,
} from "@epsilon-reviewer/protocol/model";
import type { ResultDocument } from "@epsilon-reviewer/protocol/result";
import { resultFileName } from "@epsilon-reviewer/protocol/result";
import type { ScenarioClient } from "../review-entry.ts";
import { ApiError } from "./errors.ts";
import type { DesktopTransport, Transport } from "./transport.ts";

/** 画面に残しておく文書（解析結果）の数。残っている文書は、開き直しても読み込み直さない。 */
const DOCUMENT_CACHE_SIZE = 2;
/** ダウンロードを始めてから blob の URL を解放するまでの時間（ms）。 */
const DOWNLOAD_URL_LIFETIME_MS = 1000;
/** 共有の id の形式。解析結果の id と同じ UUID。 */
const RESULT_ID =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;

/** 書き出しの結果。downloaded は Web でダウンロードを始めたことを、saved と cancelled はデスクトップの保存ダイアログで保存したか取り消したかを表す。 */
export type ExportOutcome = "downloaded" | "saved" | "cancelled";

export type DesktopSettingsAccess = Pick<
  DesktopTransport,
  "settings" | "setLanguage" | "chooseResultsDirectory"
>;

export interface ReviewerApi {
  readonly platform: Transport["platform"];
  /** デスクトップの設定を読み書きする操作。Web では null。 */
  readonly desktop: DesktopSettingsAccess | null;
  models(signal?: AbortSignal): Promise<ModelCatalog>;
  history(signal?: AbortSignal): Promise<HistoryList>;
  importUrl(url: string): Promise<ImportedRecord>;
  importFile(file: File): Promise<ImportedRecord>;
  reanalyse(resultId: string): Promise<ImportedRecord>;
  discardRecord(recordId: string): Promise<void>;
  start(recordId: string, model: ModelKey): Promise<AnalysisStarted>;
  job(jobId: string, signal?: AbortSignal): Promise<JobSnapshot>;
  cancel(jobId: string): Promise<JobSnapshot>;
  result(resultId: string, signal?: AbortSignal): Promise<ResultDocument>;
  remove(resultId: string): Promise<void>;
  export(resultId: string): Promise<ExportOutcome>;
  shareLink(resultId: string, signal?: AbortSignal): Promise<ShareLink>;
  sharedResult(resultId: string, signal?: AbortSignal): Promise<ResultDocument>;
  /** もしもを評価するクライアントを作る。共有リンクで見ているときは share を、オーナー（デスクトップも含む）は owner を渡す。 */
  scenarioClient(resultId: string, access: "owner" | "share"): ScenarioClient;
}

export function createApi(transport: Transport): ReviewerApi {
  // 最後に開いたのが古い文書から順に並ぶ（Map の挿入順）。開き直した文書は末尾へ移すので、先頭がいちばん長く開いていない文書。
  const documents = new Map<string, ResultDocument>();
  const remember = (resultId: string, document: ResultDocument) => {
    documents.delete(resultId);
    documents.set(resultId, document);
    if (documents.size > DOCUMENT_CACHE_SIZE)
      documents.delete(documents.keys().next().value!);
  };
  return {
    platform: transport.platform,
    desktop: transport.platform === "desktop" ? transport : null,
    models: (signal) => transport.call("models", {}, { signal }),
    history: (signal) => transport.call("history", {}, { signal }),
    importUrl: (url) => transport.call("importTenhou", { url }),
    async importFile(file) {
      if (file.size > RECORD_SIZE_LIMIT)
        throw new ApiError(
          "record_too_large",
          `The game record exceeds ${RECORD_SIZE_LIMIT} bytes.`,
        );
      if (transport.platform === "desktop") {
        const path = transport.pathForFile(file);
        if (path !== "") return transport.call("importFile", { path });
      }
      return transport.call("importBytes", {}, { body: file });
    },
    reanalyse: (resultId) => transport.call("importStored", { resultId }),
    discardRecord: (recordId) => transport.call("discardRecord", { recordId }),
    start: (recordId, { modelId, revision }) =>
      transport.call("startAnalysis", { recordId, modelId, revision }),
    job: (jobId, signal) => transport.call("job", { jobId }, { signal }),
    cancel: (jobId) => transport.call("cancelJob", { jobId }),
    async result(resultId, signal) {
      const document =
        documents.get(resultId) ??
        (await transport.call("result", { resultId }, { signal }));
      remember(resultId, document);
      return document;
    },
    async remove(resultId) {
      await transport.call("deleteResult", { resultId });
      documents.delete(resultId);
    },
    async export(resultId) {
      if (transport.platform === "desktop")
        return (await transport.exportResult(resultId)) ? "saved" : "cancelled";
      const url = URL.createObjectURL(
        await transport.call("downloadResult", { resultId }),
      );
      const link = document.createElement("a");
      link.href = url;
      link.download = resultFileName(resultId);
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), DOWNLOAD_URL_LIFETIME_MS);
      return "downloaded";
    },
    shareLink: (resultId, signal) =>
      transport.call("shareLink", { resultId }, { signal }),
    async sharedResult(resultId, signal) {
      if (!RESULT_ID.test(resultId))
        throw new ApiError(
          "share_not_found",
          "The shared analysis link is invalid.",
          404,
        );
      return transport.call("sharedResult", { resultId }, { signal });
    },
    scenarioClient(resultId, access) {
      const command = access === "share" ? "sharedScenario" : "scenario";
      return {
        evaluate: (query, signal) =>
          transport.call(command, { resultId, ...query }, { signal }),
      };
    },
  };
}
