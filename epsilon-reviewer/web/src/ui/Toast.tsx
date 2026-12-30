import { useEffect } from "react";
import type { MessageKey } from "../language/catalog.ts";
import { useLanguage } from "../language/useLanguage";

const DURATION_MS = 4200;

/** 操作が済んだ事を、しばらくの間だけ出す知らせ。時間が過ぎたら onExpire を呼ぶ。 */
export function Toast({
  message,
  onExpire,
}: {
  message: MessageKey;
  onExpire: () => void;
}) {
  const { t } = useLanguage();
  useEffect(() => {
    const timer = setTimeout(onExpire, DURATION_MS);
    return () => clearTimeout(timer);
  }, [message]);
  return (
    <div className="toast" role="status">
      {t(message)}
    </div>
  );
}
