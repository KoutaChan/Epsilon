import { Info, Settings } from "lucide-react";
import { tileAsset } from "../components/tileAssets.ts";
import { TableStyleSelect } from "../features/replay/TableStyleSelect";
import { LanguageSelect } from "../language/LanguageSelect";
import { useLanguage } from "../language/LanguageProvider";

/** 画面上部のヘッダー。設定を開く処理（onSettings）はデスクトップだけで渡し、Web では null にして設定のボタンを出さない。 */
export function AppHeader({
  busy,
  onSettings,
  onStorage,
}: {
  busy: boolean;
  onSettings: (() => void) | null;
  onStorage: () => void;
}) {
  const { t } = useLanguage();
  return (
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
        {onSettings && (
          <button
            className="icon-button"
            aria-label={t("settings.title")}
            disabled={busy}
            onClick={onSettings}
          >
            <Settings />
          </button>
        )}
        <button className="storage-button" onClick={onStorage}>
          <Info />
          <span>{t("storage.title")}</span>
        </button>
      </div>
    </header>
  );
}
