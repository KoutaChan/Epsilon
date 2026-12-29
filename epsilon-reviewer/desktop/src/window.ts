import { BrowserWindow, dialog } from "electron";
import type { Dialogs } from "./bridge.ts";
import type { Messages } from "./language.ts";

/**
 * メインウィンドウを作る。新しいウィンドウを開くこと、ほかのページへの移動、権限の要求は、全て断る。
 *
 * @param icon 画像のパス
 * @param preload preload の台本のパス
 */
export function createMainWindow(
  title: string,
  icon: string,
  preload: string,
): BrowserWindow {
  const window = new BrowserWindow({
    width: 1440,
    height: 960,
    minWidth: 360,
    minHeight: 500,
    icon,
    title,
    autoHideMenuBar: true,
    backgroundColor: "#f5f6fa",
    webPreferences: {
      preload,
      sandbox: true,
      contextIsolation: true,
      nodeIntegration: false,
    },
  });
  const { webContents } = window;
  webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  webContents.on("will-navigate", (event) => event.preventDefault());
  webContents.session.setPermissionRequestHandler((_contents, _name, decide) =>
    decide(false),
  );
  webContents.session.setPermissionCheckHandler(() => false);
  return window;
}

/** ウィンドウに重ねるネイティブのダイアログ。 */
export function nativeDialogs(
  window: BrowserWindow,
  messages: () => Messages,
): Dialogs {
  return {
    async chooseDirectory(current) {
      const { canceled, filePaths } = await dialog.showOpenDialog(window, {
        title: messages()["desktop.directoryTitle"],
        defaultPath: current,
        properties: ["openDirectory", "createDirectory"],
      });
      return canceled ? null : (filePaths[0] ?? null);
    },
    async chooseExportFile(name) {
      const { canceled, filePath } = await dialog.showSaveDialog(window, {
        title: messages()["desktop.exportTitle"],
        defaultPath: name,
        filters: [
          {
            name: messages()["desktop.exportFilter"],
            extensions: ["epsilon-reviewer.json.gz"],
          },
        ],
      });
      return canceled ? null : filePath || null;
    },
  };
}
