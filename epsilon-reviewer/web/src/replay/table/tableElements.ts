import { createRef, type RefCallback, type RefObject } from "react";
import type { SeatSlot } from "../document/seats.ts";
import type { TableHost } from "./renderer/types.ts";

/** 卓の描画が使う要素の ref。画面の部品が要素に付け、描画がそのまま読む。 */
export interface TableElements extends TableHost {
  readonly root: RefObject<HTMLDivElement | null>;
  readonly device: RefObject<HTMLDivElement | null>;
  readonly labels: Readonly<Record<SeatSlot, RefObject<HTMLDivElement | null>>>;
  readonly dora: RefObject<HTMLDivElement | null>;
  /** 再生の操作の要素に付ける ref。要素が外れたら、その要素を controls から除く。 */
  readonly control: RefCallback<Element>;
}

export function createTableElements(): TableElements {
  const controls = new Set<Element>();
  return {
    root: createRef(),
    device: createRef(),
    board: createRef(),
    labels: {
      south: createRef(),
      east: createRef(),
      north: createRef(),
      west: createRef(),
    },
    dora: createRef(),
    playback: createRef(),
    panel: createRef(),
    candidates: createRef(),
    controls,
    control: (element) => {
      if (!element) return;
      controls.add(element);
      return () => {
        controls.delete(element);
      };
    },
  };
}
