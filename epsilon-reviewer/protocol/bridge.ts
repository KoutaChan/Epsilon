import type { CommandRequest, RendererCommandName } from "./commands.ts";
import type { ErrorBody } from "./errors.ts";

// デスクトップ版の画面とメインプロセスをつなぐブリッジ。preload が window.epsilonReviewer に置く。

export interface DesktopSettings {
  /** 解析結果の保存先のフォルダー（絶対パス）。 */
  resultsDirectory: string;
  /** 言語の id（language/<id>/ のフォルダー名）。 */
  language: string;
}

/** 呼び出しの応答。例外を IPC の向こうへ投げるとエラーコードが消えるので、失敗も値で返す。 */
export type BridgeReply<T> =
  | { ok: true; value: T }
  | { ok: false; error: ErrorBody };

export interface ReviewerBridge {
  /**
   * Java の操作を呼ぶ。応答は JSON の値か、文書を返す操作（result）では gzip の ArrayBuffer。
   *
   * @param body importBytes で渡す牌譜のバイト列
   */
  invoke<N extends RendererCommandName>(
    command: N,
    request: CommandRequest<N>,
    body?: ArrayBuffer,
  ): Promise<BridgeReply<unknown>>;
  /** 選んだファイルやドロップしたファイルの絶対パスを返す。パスの無いファイルなら空の文字列。 */
  pathForFile(file: File): string;
  settings(): Promise<BridgeReply<DesktopSettings>>;
  setLanguage(language: string): Promise<BridgeReply<void>>;
  /**
   * フォルダーを選ぶダイアログを出し、選ばれたフォルダーを保存先にして Java を起動し直す。応答はそのフォルダーで、起動し
   * 直さなかったら（取り消されたか、保存先が今と同じなら）null。解析が待ちか実行中なら analysis_active で断る。
   */
  chooseResultsDirectory(): Promise<BridgeReply<string | null>>;
  /** 保存のダイアログを出し、解析結果をファイルに書き出す。応答は、保存したら true、取り消されたら false。 */
  exportResult(resultId: string): Promise<BridgeReply<boolean>>;
}

/** メインプロセスが受ける呼び出し。IPC のチャンネルの名前にもそのまま使う。 */
export type BridgeCall = Exclude<keyof ReviewerBridge, "pathForFile">;

declare global {
  interface Window {
    epsilonReviewer?: ReviewerBridge;
  }
}
