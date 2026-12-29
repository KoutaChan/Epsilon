import type { HistoryEntry } from "@epsilon-reviewer/protocol/model";
import { Check, Copy, LoaderCircle } from "lucide-react";
import { useRef, useState } from "react";
import { client } from "../client/platform";
import { errorText, playerName } from "../language/format.ts";
import { useLanguage } from "../language/useLanguage";
import { Dialog } from "../ui/Dialog";
import { useResource } from "../ui/useResource.ts";
import "./sharing.css";

/**
 * 共有リンクのダイアログ。HTTP の接続やブラウザーの権限のためにコピーできなければ、リンクを選んだ状態にして、手で
 * コピーしてもらう。
 */
export function ShareDialog({
  result: { resultId, record },
  onClose,
}: {
  result: Pick<HistoryEntry, "resultId" | "record">;
  onClose: () => void;
}) {
  const { t } = useLanguage();
  const link = useResource(
    (signal) => client.send("shareLink", { resultId }, { signal }),
    [resultId],
  );
  const [outcome, setOutcome] = useState<"copied" | "copyManually" | null>(
    null,
  );
  const field = useRef<HTMLInputElement>(null);

  const copy = async (url: string) => {
    setOutcome(null);
    try {
      await navigator.clipboard.writeText(url);
      setOutcome("copied");
    } catch {
      field.current?.select();
      setOutcome("copyManually");
    }
  };
  return (
    <Dialog title={t("share.title")} onClose={onClose}>
      <p className="share-players">
        {record.names
          .map((name, seat) => playerName(name, seat, t))
          .join(t("common.listSeparator"))}
      </p>
      <p>{t("share.description")}</p>
      {link.status === "loading" && (
        <div className="share-loading" role="status">
          <LoaderCircle className="spin" aria-hidden="true" />
          {t("share.loading")}
        </div>
      )}
      {link.status === "error" && (
        <div className="share-error" role="alert">
          <p>{errorText(link.error, t)}</p>
          <button className="button" onClick={link.reload}>
            {t("common.retry")}
          </button>
        </div>
      )}
      {link.status === "ready" && (
        <>
          <label className="share-link-field">
            <span>{t("share.url")}</span>
            <input
              ref={field}
              type="url"
              value={link.value.url}
              readOnly
              spellCheck={false}
              onFocus={(event) => event.currentTarget.select()}
            />
          </label>
          <div className="share-copy-status" role="status">
            {outcome && t(`share.${outcome}`)}
          </div>
          <div className="dialog-actions">
            <button
              className="button primary"
              onClick={() => void copy(link.value.url)}
            >
              {outcome === "copied" ? (
                <Check aria-hidden="true" />
              ) : (
                <Copy aria-hidden="true" />
              )}
              {t("share.copy")}
            </button>
          </div>
        </>
      )}
    </Dialog>
  );
}
