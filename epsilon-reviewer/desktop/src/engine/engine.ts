import type { StdioCommandName } from "@epsilon-reviewer/protocol/commands";
import type { EngineLaunch } from "./launch.ts";
import { EngineSession, engineStopped } from "./session.ts";

/**
 * Java のエンジン。子プロセスを 1 つ動かし、落ちたら次の要求で起動し直す。Java が起動の失敗（data_locked など）を
 * 知らせたら、restart まではどの要求にもそのエラーを返す。
 */
export class Engine {
  readonly #launch: () => EngineLaunch;
  #session: EngineSession | null = null;
  #stopped = false;
  /** 1 つずつ順に行う restart と stop の、最後の 1 つ。要求は、これが済んでから送る。 */
  #transition: Promise<void> = Promise.resolve();

  /** @param launch 起動のたびに呼ぶ関数。その時点の保存先を読む */
  constructor(launch: () => EngineLaunch) {
    this.#launch = launch;
  }

  /** Java が知らせた起動の失敗のままか。 */
  get failed(): boolean {
    return this.#session !== null && this.#session.failure !== null;
  }

  /**
   * 子プロセスを起動する。起動できなくても（ログのフォルダーを作れないときなど）、次の要求でもう一度試す。stop の後は
   * 起動しない。
   */
  start(): void {
    if (this.#stopped) return;
    try {
      this.#session = new EngineSession(this.#launch());
    } catch (error) {
      this.#session = null;
      console.error("The analysis engine could not start:", error);
    }
  }

  /**
   * 要求を送り、応答の JSON の値か、文書の応答なら本文を返す。
   *
   * @throws ApiError Java が断ったか、エンジンが動いていないとき
   */
  async request(
    command: StdioCommandName,
    request: unknown,
    body?: ArrayBuffer,
  ): Promise<unknown> {
    await this.#transition;
    const ended = this.#session === null || this.#session.ended;
    if (ended && !this.failed) this.start();
    if (this.#session === null) throw engineStopped();
    return this.#session.request(command, request, body);
  }

  /** 子プロセスを止め、その時点の設定で起動し直す。 */
  restart(): Promise<void> {
    return this.#serialize(async () => {
      await this.#session?.stop();
      this.start();
    });
  }

  /** アプリを終えるときに、子プロセスを止める。この後の要求は断る。 */
  stop(): Promise<void> {
    return this.#serialize(async () => {
      this.#stopped = true;
      await this.#session?.stop();
    });
  }

  #serialize(step: () => Promise<void>): Promise<void> {
    this.#transition = this.#transition.then(step);
    return this.#transition;
  }
}
