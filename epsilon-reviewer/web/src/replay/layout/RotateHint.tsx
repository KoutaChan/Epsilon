import { Smartphone } from "lucide-react";
import { useSyncExternalStore } from "react";
import { useLanguage } from "../../language/useLanguage";
import { useSetting } from "../../settings/deviceSetting.ts";
import { rotateHint } from "../../settings/settings.ts";

const TOUCH_QUERY = "(pointer: coarse)";

const isTouch = () => matchMedia(TOUCH_QUERY).matches;

function subscribe(listener: () => void) {
  const query = matchMedia(TOUCH_QUERY);
  query.addEventListener("change", listener);
  return () => query.removeEventListener("change", listener);
}

/**
 * 縦に持った端末で卓の上に重ね、横向きにするよう案内する。一度閉じた端末と、指で触らない端末（幅を狭めたウィンドウ）
 * では出さない。
 */
export function RotateHint() {
  const { t } = useLanguage();
  const touch = useSyncExternalStore(subscribe, isTouch);
  const [hint, setHint] = useSetting(rotateHint);
  if (!touch || hint === "dismissed") return null;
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
        <button type="button" autoFocus onClick={() => setHint("dismissed")}>
          {t("replay.rotateHintKeep")}
        </button>
      </div>
    </div>
  );
}
