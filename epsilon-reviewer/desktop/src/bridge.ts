import type {
  BridgeCall,
  BridgeReply,
} from "@epsilon-reviewer/protocol/bridge";
import { isRendererCommand } from "@epsilon-reviewer/protocol/commands";
import { ApiError } from "@epsilon-reviewer/protocol/errors";
import {
  jobFinished,
  type JobSnapshot,
} from "@epsilon-reviewer/protocol/model";
import { resultFileName } from "@epsilon-reviewer/protocol/result";
import type { Engine } from "./engine/engine.ts";
import type { Languages } from "./language.ts";
import type { SettingsStore } from "./settings.ts";

/** ファイルとフォルダーを選ばせるダイアログ。取り消されたら null を返す。 */
export interface Dialogs {
  chooseDirectory(current: string): Promise<string | null>;
  /** @param name 始めに入れておくファイル名 */
  chooseExportFile(name: string): Promise<string | null>;
}

/** 呼び出しごとの処理。引数は画面から来た値のままなので、使う前に確かめる。断るときは ApiError を投げる。 */
export type BridgeHandlers = Readonly<
  Record<BridgeCall, (...args: unknown[]) => Promise<unknown>>
>;

export function bridgeHandlers(
  engine: Pick<Engine, "request" | "restart" | "failed">,
  settings: SettingsStore,
  languages: Languages,
  dialogs: Dialogs,
): BridgeHandlers {
  /** 最後に始めた解析。前の解析が終わるまで次は始められないので、動いているとすればこれだけ。 */
  let latestJob: string | null = null;

  async function analysing(): Promise<boolean> {
    if (latestJob === null) return false;
    try {
      const job = await engine.request("job", { jobId: latestJob });
      return !jobFinished((job as JobSnapshot).status);
    } catch {
      // エンジンが起動し直していて、解析はもう無い。
      return false;
    }
  }

  /** @throws ApiError 解析しているとき */
  async function refuseWhileAnalysing(): Promise<void> {
    if (await analysing())
      throw new ApiError(
        "analysis_active",
        "An analysis is already queued or running.",
      );
  }

  return {
    async invoke(command, request, body) {
      if (!isRendererCommand(command))
        throw invalid(`The renderer cannot call ${String(command)}.`);
      if (body !== undefined && !(body instanceof ArrayBuffer))
        throw invalid("The body must be an ArrayBuffer.");
      const response = await engine.request(command, request, body);
      if (command === "startAnalysis")
        latestJob = (response as JobSnapshot).jobId;
      return response;
    },

    async settings() {
      return settings.value;
    },

    async setLanguage(language) {
      if (typeof language !== "string" || !languages.has(language))
        throw invalid(`Unknown language: ${String(language)}.`);
      settings.update({ language });
    },

    async chooseResultsDirectory() {
      await refuseWhileAnalysing();
      const { resultsDirectory } = settings.value;
      const chosen = await dialogs.chooseDirectory(resultsDirectory);
      // 起動し直すと取り込んだ牌譜が消えるので、同じフォルダーなら、起動に失敗しているときだけ起動し直す。
      if (chosen === null || (chosen === resultsDirectory && !engine.failed))
        return null;
      // フォルダーを選ぶ間に始まった解析も、起動し直すと消える。
      await refuseWhileAnalysing();
      settings.update({ resultsDirectory: chosen });
      await engine.restart();
      return chosen;
    },

    async exportResult(resultId) {
      if (typeof resultId !== "string")
        throw invalid("The result ID must be a string.");
      const path = await dialogs.chooseExportFile(resultFileName(resultId));
      if (path !== null)
        await engine.request("exportResult", { resultId, path });
      return path !== null;
    },
  };
}

/** 処理の結果を応答にする。ApiError のほかの失敗は operation_failed とし、ログに残す。 */
export async function replyOf<T>(
  work: () => Promise<T>,
): Promise<BridgeReply<T>> {
  try {
    return { ok: true, value: await work() };
  } catch (error) {
    if (error instanceof ApiError)
      return { ok: false, error: { code: error.code, message: error.message } };
    console.error("A bridge call failed:", error);
    return {
      ok: false,
      error: { code: "operation_failed", message: String(error) },
    };
  }
}

function invalid(message: string): ApiError {
  return new ApiError("invalid_request", message);
}
