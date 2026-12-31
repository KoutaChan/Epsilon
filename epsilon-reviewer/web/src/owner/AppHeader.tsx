import { Info, Settings } from "lucide-react";
import { useState } from "react";
import { client } from "../client/platform";
import { useLanguage } from "../language/useLanguage";
import { LanguageSelect, TableStyleSelect } from "../ui/SettingSelects";
import { tileAsset } from "../ui/tileAssets.ts";
import { SettingsDialog } from "./settings/SettingsDialog";
import { StorageDialog } from "./settings/StorageDialog";

/** 画面の上の見出し。保存先の設定は、デスクトップ版だけにある。 */
export function AppHeader({
  busy,
  onRestarted,
}: {
  busy: boolean;
  /** 保存先を選んで、解析のエンジンが起動し直した。 */
  onRestarted: () => void;
}) {
  const { t } = useLanguage();
  const [dialog, setDialog] = useState<"storage" | "settings" | null>(null);
  const { desktop } = client;
  const close = () => setDialog(null);
  return (
    <>
      <header className="app-header">
        <div className="brand">
          <img src={tileAsset("F")} alt="" width="34" height="46" />
          <h1 aria-label={t("app.title")}>
            <span>{t("app.brand")}</span>
            <span>{t("app.reviewer")}</span>
          </h1>
        </div>
        <div className="header-actions">
          <LanguageSelect />
          <TableStyleSelect />
          {desktop && (
            <button
              className="icon-button"
              aria-label={t("settings.title")}
              disabled={busy}
              onClick={() => setDialog("settings")}
            >
              <Settings />
            </button>
          )}
          <button
            className="storage-button"
            aria-label={t("storage.title")}
            onClick={() => setDialog("storage")}
          >
            <Info />
            <span>{t("storage.title")}</span>
          </button>
        </div>
      </header>
      {dialog === "storage" && <StorageDialog onClose={close} />}
      {dialog === "settings" && desktop && (
        <SettingsDialog
          desktop={desktop}
          onClose={close}
          onRestarted={onRestarted}
        />
      )}
    </>
  );
}
