import { X } from "lucide-react";
import { useLayoutEffect, useRef, type ReactNode } from "react";
import { useLanguage } from "../language/useLanguage";

/** 表示している間だけ開くモーダルのダイアログ。閉じるボタン・Esc・背景のクリックで onClose を呼ぶ。 */
export function Dialog({
  title,
  children,
  onClose,
}: {
  title: string;
  children: ReactNode;
  onClose: () => void;
}) {
  const { t } = useLanguage();
  const dialog = useRef<HTMLDialogElement>(null);
  // DOM から外れる前に閉じる。閉じたとき、ブラウザーが開く前の要素へフォーカスを戻す。
  useLayoutEffect(() => {
    const element = dialog.current!;
    element.showModal();
    return () => element.close();
  }, []);
  return (
    <dialog
      className="dialog"
      ref={dialog}
      aria-label={title}
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div className="dialog-body">
        <div className="dialog-heading">
          <h2>{title}</h2>
          <button
            className="icon-button"
            aria-label={t("common.close")}
            onClick={onClose}
          >
            <X />
          </button>
        </div>
        {children}
      </div>
    </dialog>
  );
}
