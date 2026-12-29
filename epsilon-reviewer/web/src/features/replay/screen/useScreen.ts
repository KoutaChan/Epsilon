import { useLayoutEffect, useState, type RefObject } from "react";
import { useTableStyle } from "../../../device/tableStyle.ts";
import {
  screenForm,
  screenFrame,
  type Frame,
  type ScreenForm,
  type Viewport,
} from "./screenForm.ts";

export interface Screen {
  readonly form: ScreenForm;
  /** 卓と部品を並べる枠。 */
  readonly frame: Frame;
}

/**
 * 再生の画面の大きさを測り、卓の見せ方と合わせて画面の形と、卓と部品を並べる枠を決める。
 *
 * @param root 再生の画面のいちばん外の要素
 */
export function useScreen(root: RefObject<HTMLElement | null>): Screen {
  const [viewport, setViewport] = useState<Viewport>(() => ({
    width: window.innerWidth,
    height: window.innerHeight,
  }));
  const [tableStyle] = useTableStyle();
  useLayoutEffect(() => {
    const element = root.current!;
    const observer = new ResizeObserver(() => {
      const box = element.getBoundingClientRect();
      const width = Math.round(box.width),
        height = Math.round(box.height);
      setViewport((previous) =>
        previous.width === width && previous.height === height
          ? previous
          : { width, height },
      );
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, [root]);
  const form = screenForm(viewport, tableStyle);
  return { form, frame: screenFrame(viewport, form) };
}
