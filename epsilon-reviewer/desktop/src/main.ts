import { ApiError } from "@epsilon-reviewer/protocol/errors";
import { app, dialog, ipcMain } from "electron";
import path from "node:path";
import { bridgeHandlers, replyOf } from "./bridge.ts";
import { Engine } from "./engine/engine.ts";
import { engineLaunch } from "./engine/launch.ts";
import { loadLanguages, matchLanguage } from "./language.ts";
import { fromPage, pageUrl, registerScheme, servePage } from "./page.ts";
import { SettingsStore } from "./settings.ts";
import { createMainWindow, nativeDialogs } from "./window.ts";

const APP_NAME = "Epsilon AI Reviewer";

/** アプリを始める。最初の await より前の事は、Electron の準備ができる前に済ませなければならない。 */
async function start(): Promise<void> {
  app.setName(APP_NAME);
  const userData = profileDirectory();
  app.setPath("userData", userData);
  registerScheme();
  const page = pageUrl(process.env.EPSILON_REVIEWER_DEV_URL);
  // userData ごとに 1 つだけ起動する。
  if (!app.requestSingleInstanceLock()) return app.quit();
  await app.whenReady();

  const languages = loadLanguages(resource("language", "../language"));
  const settings = new SettingsStore(
    path.join(userData, "settings.json"),
    {
      resultsDirectory: path.join(app.getPath("documents"), "epsilon-reviewer"),
      language: matchLanguage(app.getLocale(), languages),
    },
    (language) => languages.has(language),
  );
  const messages = () => languages.get(settings.value.language)!;

  // Java は、画面を読み込んでいる間に起動しておく。
  const engine = new Engine(() =>
    engineLaunch(
      resource("engine", "engine"),
      userData,
      settings.value.resultsDirectory,
    ),
  );
  engine.start();
  app.on("will-quit", (event) => {
    event.preventDefault();
    void engine.stop().finally(() => app.exit());
  });

  servePage(resource("web", "../web/dist"));
  const window = createMainWindow(
    messages()["app.title"],
    resource("icon.png", "../assets/icon.png"),
    path.join(app.getAppPath(), "dist", "preload.cjs"),
  );
  app.on("second-instance", () => {
    // ウィンドウを閉じて、Java が止まるのを待っている間のことがある。
    if (window.isDestroyed()) return;
    if (window.isMinimized()) window.restore();
    window.focus();
  });
  const dialogs = nativeDialogs(window, messages);
  const handlers = bridgeHandlers(engine, settings, languages, dialogs);
  for (const [name, handle] of Object.entries(handlers))
    ipcMain.handle(name, (event, ...args: unknown[]) =>
      replyOf(async () => {
        if (!fromPage(event, window, page))
          throw new ApiError(
            "invalid_request",
            "The IPC sender is not trusted.",
          );
        return handle(...args);
      }),
    );
  await window.loadURL(page).catch((error: unknown) => {
    throw new Error(
      `${messages()["desktop.startupFailure"]}\n\n${String(error)}`,
    );
  });
}

/**
 * 設定・ログ・キャッシュを置くフォルダー。EPSILON_REVIEWER_PROFILE があれば、そこにする。
 *
 * @throws Error EPSILON_REVIEWER_PROFILE が絶対パスでないとき
 */
function profileDirectory(): string {
  const profile = process.env.EPSILON_REVIEWER_PROFILE;
  if (!profile) return path.join(app.getPath("appData"), "epsilon-reviewer");
  if (!path.isAbsolute(profile))
    throw new Error("EPSILON_REVIEWER_PROFILE must be an absolute path.");
  return profile;
}

/** アプリに同梱した物の場所。パッケージしていなければ、作業ツリーの物（desktop からの相対パス）を使う。 */
function resource(packaged: string, source: string): string {
  return app.isPackaged
    ? path.join(process.resourcesPath, packaged)
    : path.join(app.getAppPath(), source);
}

start().catch((error: unknown) => {
  console.error("The application could not start:", error);
  dialog.showErrorBox(
    APP_NAME,
    error instanceof Error ? error.message : String(error),
  );
  app.quit();
});
