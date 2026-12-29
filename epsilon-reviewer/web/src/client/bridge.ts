import type {
  BridgeReply,
  DesktopSettings,
  ReviewerBridge,
} from "@epsilon-reviewer/protocol/bridge";
import {
  COMMANDS,
  isRendererCommand,
  type CommandName,
  type CommandRequest,
  type CommandResponse,
} from "@epsilon-reviewer/protocol/commands";
import { ApiError } from "./errors.ts";
import type { Send, SendOptions } from "./send.ts";

/** デスクトップ版だけの操作。 */
export interface Desktop {
  /** 選んだファイルやドロップしたファイルの絶対パス。パスの無いファイルでは空の文字列。 */
  pathForFile(file: File): string;
  settings(): Promise<DesktopSettings>;
  setLanguage(language: string): Promise<DesktopSettings>;
  chooseResultsDirectory(): Promise<DesktopSettings>;
  /** 保存のダイアログを出して書き出す。保存したら true、取り消したら false。 */
  exportResult(resultId: string): Promise<boolean>;
}

/** デスクトップ版の Send。ブリッジを通して Java の子プロセスへ送る。 */
export function sendThrough(bridge: ReviewerBridge): Send {
  return async <N extends CommandName>(
    command: N,
    request: CommandRequest<N>,
    { body, signal }: SendOptions = {},
  ) => {
    if (!isRendererCommand(command))
      throw new TypeError(`${command} is not available on the desktop.`);
    signal?.throwIfAborted();
    // IPC で送れるのは ArrayBuffer だけ。
    const reply = await bridge.invoke(
      command,
      request as never,
      await body?.arrayBuffer(),
    );
    signal?.throwIfAborted();
    if (!reply.ok) throw new ApiError(reply.error.code, reply.error.message);
    const value =
      COMMANDS[command].response === "document"
        ? await readDocument(reply.body)
        : reply.response;
    return value as CommandResponse<N>;
  };
}

export function desktopOf(bridge: ReviewerBridge): Desktop {
  return {
    pathForFile: (file) => bridge.pathForFile(file),
    settings: async () => unwrap(await bridge.settings()),
    setLanguage: async (language) => unwrap(await bridge.setLanguage(language)),
    chooseResultsDirectory: async () =>
      unwrap(await bridge.chooseResultsDirectory()),
    exportResult: async (resultId) =>
      unwrap(await bridge.exportResult(resultId)).saved,
  };
}

/** gzip のまま届く解析結果の文書を展開して読む。 */
async function readDocument(body: ArrayBuffer | undefined): Promise<unknown> {
  try {
    const text = new Blob([body!])
      .stream()
      .pipeThrough(new DecompressionStream("gzip"));
    return await new Response(text).json();
  } catch {
    throw new ApiError("invalid_response", "The document could not be read.");
  }
}

function unwrap<T>(reply: BridgeReply<T>): T {
  if (!reply.ok) throw new ApiError(reply.error.code, reply.error.message);
  return reply.value;
}
