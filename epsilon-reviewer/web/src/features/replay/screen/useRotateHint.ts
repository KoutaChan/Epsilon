import { useCallback, useEffect, useState } from "react";
import { storedSetting } from "../../../device/storedSetting.ts";

const setting = storedSetting("epsilon-reviewer.rotateHint");
const DISMISSED = "dismissed";
const TOUCH_QUERY = "(pointer: coarse)";

export interface RotateHint {
  /** 横向きにするよう案内するか。 */
  readonly visible: boolean;
  /** 案内を閉じ、この端末では次から出さない。 */
  dismiss(): void;
}

/**
 * 指で触る端末を縦に持って卓を見ているときに、横向きにするよう案内するかを決める。マウスで操作する画面は、幅を
 * 狭めて縦長の配置になっても案内しない。閉じたことを端末に残せないウィンドウでは、開くたびに案内する。
 *
 * @param portrait 卓が縦長の配置か
 */
export function useRotateHint(portrait: boolean): RotateHint {
  const [touch, setTouch] = useState(() => matchMedia(TOUCH_QUERY).matches);
  const [dismissed, setDismissed] = useState(
    () => setting.read() === DISMISSED,
  );
  useEffect(() => {
    const query = matchMedia(TOUCH_QUERY);
    const changed = () => setTouch(query.matches);
    query.addEventListener("change", changed);
    return () => query.removeEventListener("change", changed);
  }, []);
  const dismiss = useCallback(() => {
    setDismissed(true);
    setting.write(DISMISSED);
  }, []);
  return { visible: portrait && touch && !dismissed, dismiss };
}
