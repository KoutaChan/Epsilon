import {
  net,
  protocol,
  type BrowserWindow,
  type IpcMainInvokeEvent,
} from "electron";
import path from "node:path";
import { pathToFileURL } from "node:url";

const SCHEME = "epsilon-reviewer";
const HOST = "app";

/** アプリのスキームを特権付きで登録する。アプリの準備ができる前に呼ぶ。 */
export function registerScheme(): void {
  protocol.registerSchemesAsPrivileged([
    {
      scheme: SCHEME,
      privileges: {
        standard: true,
        secure: true,
        supportFetchAPI: true,
        corsEnabled: true,
      },
    },
  ]);
}

/**
 * ウィンドウで開く画面の URL。ふつうは epsilon-reviewer://app/ で、開発のときは Vite の URL。
 *
 * @param development EPSILON_REVIEWER_DEV_URL の値
 * @throws Error development が、localhost か 127.0.0.1 の http の URL でないとき
 */
export function pageUrl(development: string | undefined): string {
  if (!development) return `${SCHEME}://${HOST}/`;
  if (!/^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?\/?$/.test(development))
    throw new Error(
      "EPSILON_REVIEWER_DEV_URL must point to a local Vite server.",
    );
  return development;
}

/** epsilon-reviewer://app/ の下で、フォルダーの中のファイルを返す。返すのは GET だけで、フォルダーの外は返さない。 */
export function servePage(directory: string): void {
  const refuse = (status: number) => new Response(null, { status });
  protocol.handle(SCHEME, async ({ method, url }) => {
    const { hostname, pathname } = new URL(url);
    if (method !== "GET" || hostname !== HOST) return refuse(403);
    try {
      const name = pathname === "/" ? "/index.html" : pathname;
      const file = path.join(directory, decodeURIComponent(name));
      if (!file.startsWith(directory + path.sep)) return refuse(403);
      return await net.fetch(pathToFileURL(file).toString());
    } catch {
      return refuse(404);
    }
  });
}

/** IPC が、ウィンドウで開いた画面のメインフレームから来たか。 */
export function fromPage(
  { senderFrame }: IpcMainInvokeEvent,
  window: BrowserWindow,
  page: string,
): boolean {
  if (senderFrame === null || senderFrame !== window.webContents.mainFrame)
    return false;
  const [sender, expected] = [new URL(senderFrame.url), new URL(page)];
  return sender.protocol === expected.protocol && sender.host === expected.host;
}
