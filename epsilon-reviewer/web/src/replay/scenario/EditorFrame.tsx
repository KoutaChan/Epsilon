import { X } from "lucide-react";
import type { ReactNode } from "react";
import { useLanguage } from "../../language/useLanguage";
import { useReplay } from "../ReplayContext.ts";
import { restore, spotKey, type Spot } from "./edit.ts";
import { canRestore } from "./limits.ts";
import { useEditing } from "./useEditing.ts";

/** 編集の欄に共通の枠。上に見出し・元の値・閉じるボタンを、いちばん下に「元に戻す」ボタンを置く。 */
export function EditorFrame({
  spot,
  title,
  was,
  children,
}: {
  spot: Spot;
  title: string;
  /** 元の値。 */
  was: string;
  children: ReactNode;
}) {
  const { t } = useLanguage();
  const { base, table, original, select, change } = useEditing();
  const edited = useReplay().scenario.changed.has(spotKey(spot));
  return (
    <>
      <div className="em-scenario-editor-head">
        <strong>{title}</strong>
        <span>{t("scenario.was", { value: was })}</span>
        <button
          aria-label={t("scenario.close")}
          title={t("scenario.close")}
          onClick={() => select(null)}
        >
          <X aria-hidden="true" />
        </button>
      </div>
      {children}
      <button
        className="em-scenario-restore"
        disabled={!edited || !canRestore(base, table, spot)}
        onClick={() => change(restore(table, original, spot))}
      >
        {t("scenario.restore")}
      </button>
    </>
  );
}
