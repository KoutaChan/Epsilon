import type {
  CommandName,
  CommandRequest,
  CommandResponse,
} from "@epsilon-reviewer/protocol/commands";

export interface SendOptions {
  /** importBytes で送る牌譜。 */
  readonly body?: Blob;
  readonly signal?: AbortSignal;
}

/**
 * 操作の表（COMMANDS）にある操作を 1 つ送り、応答を返す。失敗したら ApiError を、中止されたら signal の理由を
 * 投げる。
 */
export type Send = <N extends CommandName>(
  command: N,
  request: CommandRequest<N>,
  options?: SendOptions,
) => Promise<CommandResponse<N>>;
