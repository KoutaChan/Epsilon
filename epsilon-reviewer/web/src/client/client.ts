import { RECORD_SIZE_LIMIT } from "@epsilon-reviewer/protocol/commands";
import { ApiError } from "@epsilon-reviewer/protocol/errors";
import type { ImportedRecord } from "@epsilon-reviewer/protocol/model";
import { resultFileName } from "@epsilon-reviewer/protocol/result";
import type { Desktop } from "./bridge.ts";
import type { Send } from "./send.ts";

/** ダウンロードを始めてから、blob の URL を解放するまでの時間（ms）。 */
const DOWNLOAD_URL_LIFETIME_MS = 1000;

/** 書き出しの結果。Web 版ではダウンロードを始め（downloaded）、デスクトップ版では保存するか取り消す。 */
export type ExportOutcome = "downloaded" | "saved" | "cancelled";

/** 画面から行う操作。送るだけの操作は send で送る。 */
export interface Client {
  readonly send: Send;
  /** デスクトップ版だけの操作。Web 版では null。 */
  readonly desktop: Desktop | null;
  /** 牌譜のファイルを取り込む。大きすぎるファイルは、送らずに record_too_large で断る。 */
  importFile(file: File): Promise<ImportedRecord>;
  /** 解析結果をファイルに書き出す。 */
  exportResult(resultId: string): Promise<ExportOutcome>;
}

export function createClient(send: Send, desktop: Desktop | null): Client {
  return {
    send,
    desktop,
    async importFile(file) {
      if (file.size > RECORD_SIZE_LIMIT)
        throw new ApiError(
          "record_too_large",
          `The game record exceeds ${RECORD_SIZE_LIMIT} bytes.`,
        );
      const path = desktop?.pathForFile(file);
      return path
        ? send("importFile", { path })
        : send("importBytes", {}, { body: file });
    },
    async exportResult(resultId) {
      if (desktop)
        return (await desktop.exportResult(resultId)) ? "saved" : "cancelled";
      download(
        await send("downloadResult", { resultId }),
        resultFileName(resultId),
      );
      return "downloaded";
    },
  };
}

function download(content: Blob, name: string): void {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(content);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), DOWNLOAD_URL_LIFETIME_MS);
}
