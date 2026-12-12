import { Smartphone } from "lucide-react";
import { useLanguage } from "../../../language/LanguageProvider";

/** 縦に持った端末で卓の上に重ね、横向きにするよう案内する。 */
export function RotateHint({ onDismiss }: { onDismiss: () => void }) {
  const { t } = useLanguage();
  return (
    <div
      className="em-rotate-hint"
      role="dialog"
      aria-modal="true"
      aria-labelledby="em-rotate-hint-message"
    >
      <div className="em-rotate-hint-card">
        <Smartphone className="em-rotate-hint-icon" aria-hidden="true" />
        <p id="em-rotate-hint-message">{t("replay.rotateHint")}</p>
        <button type="button" autoFocus onClick={onDismiss}>
          {t("replay.rotateHintKeep")}
        </button>
      </div>
    </div>
  );
}
