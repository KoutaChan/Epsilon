import { client } from "../../client/platform";
import { useLanguage } from "../../language/useLanguage";
import { Dialog } from "../../ui/Dialog";

/** 何をどこに保存するかの説明。 */
export function StorageDialog({ onClose }: { onClose: () => void }) {
  const { t } = useLanguage();
  const web = client.desktop === null;
  return (
    <Dialog title={t("storage.title")} onClose={onClose}>
      <dl className="stored-fields">
        <div>
          <dt>{t("storage.game")}</dt>
          <dd>{t("storage.gameDescription")}</dd>
        </div>
        <div>
          <dt>{t("storage.analysis")}</dt>
          <dd>{t("storage.analysisDescription")}</dd>
        </div>
      </dl>
      <h3>{t("storage.location")}</h3>
      <p>{t(web ? "storage.web" : "storage.desktop")}</p>
      <p>{t(web ? "storage.cookie" : "storage.desktopTransfer")}</p>
      <p>{t("storage.delete")}</p>
      {web && <p>{t("storage.sharing")}</p>}
      <div className="dialog-actions">
        <button className="button" onClick={onClose}>
          {t("common.close")}
        </button>
      </div>
    </Dialog>
  );
}
