import type { StdioCommandName } from "@epsilon-reviewer/protocol/commands";
import { ApiError } from "@epsilon-reviewer/protocol/errors";
import type {
  EngineMessage,
  EngineRequest,
} from "@epsilon-reviewer/protocol/stdio";
import { spawn, type ChildProcessByStdio } from "node:child_process";
import { closeSync, mkdirSync, openSync, statSync } from "node:fs";
import path from "node:path";
import type { Readable, Writable } from "node:stream";
import { encodeFrame, readFrames, type Frame } from "./frames.ts";
import type { EngineLaunch } from "./launch.ts";

/** stderr のログの上限（バイト）。起動するときにこれを超えていれば、ログを空にする。 */
const STDERR_LOG_LIMIT = 1024 * 1024;

type EngineChild = ChildProcessByStdio<Writable, Readable, null>;

/** 応答を待っている要求。 */
interface Pending {
  resolve(value: unknown): void;
  reject(error: ApiError): void;
}

/**
 * 起動した Java の子プロセス 1 つ。要求に 1 から順に番号を振り、応答を番号で要求に返す（応答の順は問わない）。
 * 子プロセスが終わったら、待っている要求を、起動の失敗のエラーか engine_failed で断る。
 */
export class EngineSession {
  readonly #child: EngineChild;
  readonly #stopGraceMs: number;
  readonly #end: Promise<void>;
  readonly #pending = new Map<number, Pending>();
  #lastId = 0;
  #ended = false;
  #failure: ApiError | null = null;

  /** @throws Error 子プロセスを作れないか、ログを開けないとき */
  constructor(launch: EngineLaunch) {
    this.#stopGraceMs = launch.stopGraceMs;
    this.#child = spawnEngine(launch);
    this.#child.on("error", (error) =>
      console.error("The analysis engine process failed:", error),
    );
    // 終わりかけの子プロセスには書けないことがある。待っている要求は、終わったときに断る。
    this.#child.stdin.on("error", () => undefined);
    // close は、起動できなかったとき（ENOENT など）にも来る。
    const closed = new Promise((resolve) => this.#child.once("close", resolve));
    this.#end = Promise.all([closed, this.#read()]).then(() => this.#settle());
  }

  /** 子プロセスが終わったか。 */
  get ended(): boolean {
    return this.#ended;
  }

  /** Java が知らせた起動の失敗（data_locked など）。無ければ null。 */
  get failure(): ApiError | null {
    return this.#failure;
  }

  /**
   * 要求を送り、応答の JSON の値か、文書の応答なら本文を返す。
   *
   * @throws ApiError Java が断ったか、子プロセスが動いていないとき
   * @throws RangeError 要求がフレームの上限を超えるとき
   */
  async request(
    command: StdioCommandName,
    request: unknown,
    body?: ArrayBuffer,
  ): Promise<unknown> {
    if (this.#ended || this.#failure !== null) throw this.#refusal();
    const id = ++this.#lastId;
    const header: EngineRequest = { id, command, request };
    const chunks = encodeFrame(header, body);
    return new Promise((resolve, reject) => {
      this.#pending.set(id, { resolve, reject });
      for (const chunk of chunks) this.#child.stdin.write(chunk);
    });
  }

  /** stdin を閉じて子プロセスが終わるのを待つ。決まった時間を過ぎたら、強制的に終わらせる。 */
  async stop(): Promise<void> {
    this.#child.stdin.end();
    const timer = setTimeout(() => this.#child.kill(), this.#stopGraceMs);
    await this.#end;
    clearTimeout(timer);
  }

  async #read(): Promise<void> {
    try {
      for await (const frame of readFrames(this.#child.stdout))
        this.#accept(frame);
    } catch (error) {
      console.error("The output of the analysis engine is unreadable:", error);
      this.#child.kill();
    }
  }

  #accept({ header, body }: Frame): void {
    const message = header as EngineMessage;
    if ("event" in message) {
      if (message.event === "failed") this.#failure = failureOf(message);
      return;
    }
    const pending = this.#pending.get(message.id);
    if (pending === undefined)
      throw new Error(`No request waits for the reply ${message.id}.`);
    if (!message.ok) pending.reject(failureOf(message));
    else pending.resolve(body.byteLength > 0 ? body : message.response);
    // 応答の形が正しくなければ、ここまで来ない。待っている要求は、子プロセスを止めたときに断る。
    this.#pending.delete(message.id);
  }

  #settle(): void {
    this.#ended = true;
    for (const { reject } of this.#pending.values()) reject(this.#refusal());
    this.#pending.clear();
  }

  #refusal(): ApiError {
    return this.#failure ?? engineStopped();
  }
}

/** エンジンが止まっているときの失敗。 */
export function engineStopped(): ApiError {
  return new ApiError("engine_failed", "The analysis engine stopped.");
}

function failureOf({
  error,
}: Extract<EngineMessage, { error: unknown }>): ApiError {
  return new ApiError(error.code, error.message);
}

function spawnEngine(launch: EngineLaunch): EngineChild {
  const log = openStderrLog(launch.stderrLog);
  try {
    return spawn(launch.command, launch.args, {
      cwd: launch.cwd,
      env: launch.env,
      windowsHide: true,
      stdio: ["pipe", "pipe", log],
    }) as EngineChild;
  } finally {
    closeSync(log);
  }
}

function openStderrLog(file: string): number {
  mkdirSync(path.dirname(file), { recursive: true });
  const size = statSync(file, { throwIfNoEntry: false })?.size ?? 0;
  return openSync(file, size > STDERR_LOG_LIMIT ? "w" : "a");
}
