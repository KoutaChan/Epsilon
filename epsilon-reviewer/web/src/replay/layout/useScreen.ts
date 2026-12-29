import { useLayoutEffect, useMemo, useState, type RefObject } from "react";
import { useSetting } from "../../settings/deviceSetting.ts";
import { tableStyle } from "../../settings/settings.ts";
import { layoutScreen, type Screen, type Viewport } from "./screen.ts";

/**
 * 再生の画面の大きさを測り、卓の見せ方の設定と合わせて画面の形を決める。
 *
 * @param root 再生の画面のいちばん外の要素
 */
export function useScreen(root: RefObject<HTMLElement | null>): Screen {
  const [viewport, setViewport] = useState<Viewport>(() => ({
    width: window.innerWidth,
    height: window.innerHeight,
  }));
  const [style] = useSetting(tableStyle);
  useLayoutEffect(() => {
    const element = root.current!;
    const observer = new ResizeObserver(() => {
      const box = element.getBoundingClientRect();
      const width = Math.round(box.width);
      const height = Math.round(box.height);
      setViewport((previous) =>
        previous.width === width && previous.height === height
          ? previous
          : { width, height },
      );
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, [root]);
  return useMemo(() => layoutScreen(viewport, style), [viewport, style]);
}
