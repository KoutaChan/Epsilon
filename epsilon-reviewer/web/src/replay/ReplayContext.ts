import { createContext, useContext } from "react";
import type { Screen } from "./layout/screen.ts";
import type { Playback } from "./playback/usePlayback.ts";
import type { Scenario } from "./scenario/useScenario.ts";
import type { TableElements } from "./table/tableElements.ts";

/** 再生の画面の部品が共に使う物。 */
export interface ReplayState {
  readonly playback: Playback;
  readonly scenario: Scenario;
  readonly screen: Screen;
  readonly elements: TableElements;
  /** 再生の画面から戻るボタンの文言と、その動き。 */
  readonly back: { readonly label: string; readonly leave: () => void };
  /** 再生を止めて、共有の画面を開く。共有できない画面では null。 */
  readonly share: (() => void) | null;
}

export const ReplayContext = createContext<ReplayState | null>(null);

export function useReplay(): ReplayState {
  const replay = useContext(ReplayContext);
  if (replay === null) throw new Error("useReplay needs a ReplayContext.");
  return replay;
}
