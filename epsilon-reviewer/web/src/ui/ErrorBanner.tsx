import { CircleAlert } from "lucide-react";
import { errorText } from "../language/format.ts";
import { useLanguage } from "../language/useLanguage";

export function ErrorBanner({
  error,
  onClose,
}: {
  error: unknown;
  onClose: () => void;
}) {
  const { t } = useLanguage();
  return (
    <div className="error-banner" role="alert">
      <CircleAlert />
      <span>{errorText(error, t)}</span>
      <button className="text-button" onClick={onClose}>
        {t("common.close")}
      </button>
    </div>
  );
}
