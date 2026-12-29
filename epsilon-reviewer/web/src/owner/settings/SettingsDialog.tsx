import { FolderOpen } from "lucide-react";
import { useEffect, useState } from "react";
import type { Desktop } from "../../client/bridge.ts";
import { errorText } from "../../language/format.ts";
import { useLanguage } from "../../language/useLanguage";
import { Dialog } from "../../ui/Dialog";
import { useTask } from "../../ui/useTask.ts";

/** デスクトップ版の保存先の設定。変えるとすぐに保存する。変えている間は閉じられない。 */
export function SettingsDialog({
  desktop,
  onClose,
  onFolderChanged,
}: {
  desktop: Desktop;
  onClose: () => void;
  onFolderChanged: () => void;
}) {
  const { t } = useLanguage();
  const [directory, setDirectory] = useState<string | null>(null);
  const { run, busy, error } = useTask();
  useEffect(() => {
    run(
      () => desktop.settings(),
      ({ resultsDirectory }) => setDirectory(resultsDirectory),
    );
  }, []);
  const choose = () =>
    run(
      () => desktop.chooseResultsDirectory(),
      ({ resultsDirectory }) => {
        if (resultsDirectory === directory) return;
        setDirectory(resultsDirectory);
        onFolderChanged();
      },
    );
  return (
    <Dialog title={t("settings.title")} onClose={() => !busy && onClose()}>
      {error !== null && (
        <p className="error" role="alert">
          {errorText(error, t)}
        </p>
      )}
      {directory === null ? (
        <p role="status">{t("settings.loading")}</p>
      ) : (
        <>
          <h3>{t("settings.directory")}</h3>
          <p className="path-copy">{directory}</p>
          <button className="button" disabled={busy} onClick={choose}>
            <FolderOpen />
            {t("settings.changeDirectory")}
          </button>
        </>
      )}
    </Dialog>
  );
}
