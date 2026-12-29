import { ENGINE_ENV } from "@epsilon-reviewer/protocol/stdio";
import path from "node:path";
import native from "../../native.json" with { type: "json" };

/**
 * Java に渡す引数。Windows の java.exe は引数を ANSI のコードページで読むので、ASCII だけにし、パスは環境変数で渡す。
 * -cp は作業フォルダー（engine）からの相対パス。
 */
const JAVA_ARGUMENTS = [
  "-Xms32m",
  "-Xmx1g",
  "-XX:+UseSerialGC",
  "-Dfile.encoding=UTF-8",
  "-Dlogback.configurationFile=reviewer-stdio-logback.xml",
  "-cp",
  "lib\\epsilon-reviewer.jar",
  "com.epsilon.reviewer.StdioMain",
] as const;

/** 子プロセスの起動の仕方。 */
export interface EngineLaunch {
  readonly command: string;
  readonly args: readonly string[];
  readonly cwd: string;
  readonly env: NodeJS.ProcessEnv;
  /** stderr を追記していくファイル。 */
  readonly stderrLog: string;
  /** 止めるときに、stdin を閉じてから待つ時間（ミリ秒）。過ぎたら強制的に終わらせる。 */
  readonly stopGraceMs: number;
}

/**
 * 同梱のエンジンの起動の仕方。DJL には同梱の libtorch の CPU 版を使わせ、ダウンロードも利用状況の送信もさせない。
 *
 * @param engine エンジンのフォルダー。runtime・lib・native・models が入る
 * @param userData ログと DJL のキャッシュを置くフォルダー
 * @param resultsDirectory 解析結果の保存先
 */
export function engineLaunch(
  engine: string,
  userData: string,
  resultsDirectory: string,
): EngineLaunch {
  const logs = path.join(userData, "logs");
  const cache = path.join(userData, "djl");
  return {
    command: path.join(engine, "runtime", "bin", "java.exe"),
    args: JAVA_ARGUMENTS,
    cwd: engine,
    env: {
      ...process.env,
      // 利用者の環境にある JVM のオプションを混ぜない。
      JAVA_TOOL_OPTIONS: undefined,
      _JAVA_OPTIONS: undefined,
      JDK_JAVA_OPTIONS: undefined,
      [ENGINE_ENV.data]: resultsDirectory,
      [ENGINE_ENV.models]: path.join(engine, "models", "models.json"),
      [ENGINE_ENV.logs]: logs,
      PYTORCH_LIBRARY_PATH: path.join(engine, "native"),
      PYTORCH_FLAVOR: "cpu",
      PYTORCH_VERSION: native.libtorch,
      DJL_OFFLINE: "true",
      OPT_OUT_TRACKING: "true",
      ENGINE_CACHE_DIR: cache,
      DJL_CACHE_DIR: cache,
      OMP_NUM_THREADS: "2",
      KMP_BLOCKTIME: "1",
    },
    stderrLog: path.join(logs, "engine-stderr.log"),
    stopGraceMs: 5000,
  };
}
