import type { ErrorCode } from "@epsilon-reviewer/protocol/errors";

/** 操作の失敗。画面には code に当たる文言を出す。message は原因を調べるための英語の説明。 */
export class ApiError extends Error {
  readonly code: ErrorCode;

  constructor(code: ErrorCode, message: string) {
    super(message);
    this.name = "ApiError";
    this.code = code;
  }
}
