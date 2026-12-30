import { client } from "../../client/platform";
import { errorText } from "../../language/format.ts";
import { useLanguage } from "../../language/useLanguage";
import { Dialog } from "../../ui/Dialog";
import { useTask } from "../../ui/useTask.ts";

/** 解析結果を消す前に確かめるダイアログ。消している間は閉じられない。 */
export function DeleteDialog({
  resultId,
  onClose,
  onDeleted,
}: {
  resultId: string;
  onClose: () => void;
  onDeleted: () => void;
}) {
  const { t } = useLanguage();
  const { run, busy, error } = useTask();
  return (
    <Dialog title={t("history.deleteTitle")} onClose={() => !busy && onClose()}>
      <p>{t("history.deleteDescription")}</p>
      {!client.desktop && <p>{t("share.deleteHint")}</p>}
      {error !== null && (
        <p className="error" role="alert">
          {errorText(error, t)}
        </p>
      )}
      <div className="dialog-actions">
        <button className="button" disabled={busy} onClick={onClose}>
          {t("common.cancel")}
        </button>
        <button
          className="button danger"
          disabled={busy}
          onClick={() =>
            run(() => client.send("deleteResult", { resultId }), onDeleted)
          }
        >
          {t("history.deleteAction")}
        </button>
      </div>
    </Dialog>
  );
}
