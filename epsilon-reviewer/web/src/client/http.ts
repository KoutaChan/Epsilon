import {
  COMMANDS,
  httpTarget,
  type CommandName,
  type CommandRequest,
  type CommandResponse,
  type CommandSpec,
  type ResponseBody,
} from "@epsilon-reviewer/protocol/commands";
import { isErrorCode } from "@epsilon-reviewer/protocol/errors";
import { isFields } from "@epsilon-reviewer/protocol/values";
import { ApiError } from "./errors.ts";
import type { SendOptions } from "./send.ts";

/** Web 版の Send。サーバの HTTP のパスへ送る。共有リンクの操作にだけは Cookie を付けない。 */
export async function sendHttp<N extends CommandName>(
  command: N,
  request: CommandRequest<N>,
  { body, signal }: SendOptions = {},
): Promise<CommandResponse<N>> {
  const spec: CommandSpec = COMMANDS[command];
  if (spec.http === null) throw new TypeError(`${command} has no HTTP route.`);
  const target = httpTarget(spec.http, request);
  const init: RequestInit = {
    method: spec.http.method,
    credentials: spec.http.audience === "share" ? "omit" : "same-origin",
    signal,
  };
  if (spec.request === "json") {
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(target.body ?? {});
  } else if (spec.request === "binary") {
    init.headers = { "Content-Type": "application/octet-stream" };
    init.body = body;
  }
  const response = await settle(
    fetch(target.path, init),
    signal,
    () =>
      new ApiError("connection_failed", "Could not connect to the reviewer."),
  );
  const unreadable = () =>
    new ApiError(
      "invalid_response",
      `Unreadable response with HTTP status ${response.status}.`,
    );
  if (!response.ok) {
    const failure = await settle(response.json(), signal, unreadable);
    throw errorOf(failure) ?? unreadable();
  }
  const value = await settle(
    readBody(spec.response, response),
    signal,
    unreadable,
  );
  return value as CommandResponse<N>;
}

/** 失敗を failure の ApiError に替える。中止による失敗は、signal の理由のまま投げる。 */
async function settle<T>(
  work: Promise<T>,
  signal: AbortSignal | undefined,
  failure: () => ApiError,
): Promise<T> {
  try {
    return await work;
  } catch (error) {
    throw signal?.aborted ? error : failure();
  }
}

/** 文書の gzip（Content-Encoding）の展開と、ETag による使い回しはブラウザーに任せる。 */
async function readBody(
  kind: ResponseBody,
  response: Response,
): Promise<unknown> {
  switch (kind) {
    case "empty":
      return undefined;
    case "attachment":
      return response.blob();
    case "json":
    case "document":
      return response.json();
  }
}

/** エラーの応答の本文 {error: {code, message}} を ApiError にする。形が違えば null。 */
function errorOf(body: unknown): ApiError | null {
  const error = isFields(body) ? body.error : undefined;
  if (!isFields(error) || !isErrorCode(error.code)) return null;
  return new ApiError(
    error.code,
    typeof error.message === "string" ? error.message : "",
  );
}
