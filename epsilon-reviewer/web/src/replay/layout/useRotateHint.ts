import { useSyncExternalStore } from "react";
import { useSetting } from "../../settings/deviceSetting.ts";
import { rotateHint } from "../../settings/settings.ts";

const TOUCH_QUERY = "(pointer: coarse)";

const isTouch = () => matchMedia(TOUCH_QUERY).matches;

function subscribe(listener: () => void) {
  const query = matchMedia(TOUCH_QUERY);
  query.addEventListener("change", listener);
  return () => query.removeEventListener("change", listener);
}

export interface RotateHint {
  /** 横向きにするよう案内するか。 */
  readonly visible: boolean;
  /** 案内を閉じ、この端末では次から出さない。 */
  dismiss(): void;
}

/**
 * 指で触る端末を縦に持って卓を見ているときに、横向きにするよう案内するかを決める。マウスで操作する画面は、幅を
 * 狭めて縦長の配置になっても案内しない。
 *
 * @param portrait 卓が縦長の配置か
 */
export function useRotateHint(portrait: boolean): RotateHint {
  const touch = useSyncExternalStore(subscribe, isTouch, isTouch);
  const [hint, setHint] = useSetting(rotateHint);
  return {
    visible: portrait && touch && hint === "shown",
    dismiss: () => setHint("dismissed"),
  };
}
