import type { TableState } from "@epsilon-reviewer/protocol/result";
import { useEffect, useMemo, useRef, useState } from "react";
import { roundName, seatWind } from "../../language/format.ts";
import { useLanguage } from "../../language/useLanguage";
import type { Game } from "../document/types.ts";
import type { Screen } from "../layout/screen.ts";
import type { Playback } from "../playback/usePlayback.ts";
import { playerRowSpan } from "./renderer/geometry/rows.ts";
import { createTableRenderer } from "./renderer/tableRenderer.ts";
import type { TableRenderer, TableTargets } from "./renderer/types.ts";
import type { TableElements } from "./tableElements.ts";

export interface DrawnTable {
  /** もしもの当たり判定の形。求めていない間と、画面の形が変わってからそれに合わせて描き直すまでは null。 */
  readonly targets: TableTargets | null;
  /** 描画が失敗したか。 */
  readonly failed: boolean;
  /** 描画を作り直す。 */
  retry(): void;
}

/**
 * 卓の描画を作り、局面を渡す。
 *
 * @param state 卓に描く局面。もしもで変えた写しのこともある
 * @param targeting もしもの当たり判定を求めるか
 */
export function useTableRenderer(
  elements: TableElements,
  playback: Playback,
  screen: Screen,
  state: TableState,
  targeting: boolean,
): DrawnTable {
  const { t } = useLanguage();
  const { game, round, position, seat, reveal, animateDraw, dispatch } =
    playback;
  const { event } = position;
  const span = useMemo(() => longestRow(game), [game]);
  const [failed, setFailed] = useState(false);
  const [generation, setGeneration] = useState(0);
  const [targets, setTargets] = useState<TableTargets | null>(null);
  const renderer = useRef<TableRenderer | null>(null);
  useEffect(() => {
    const onError = (error: unknown) => {
      console.error("The table renderer failed.", error);
      setFailed(true);
      dispatch({ type: "pause" });
    };
    try {
      renderer.current = createTableRenderer(elements, span, {
        onError,
        onRestored: () => setFailed(false),
        onTargets: setTargets,
      });
    } catch (error) {
      onError(error);
    }
    return () => {
      renderer.current?.dispose();
      renderer.current = null;
      setTargets(null);
    };
  }, [elements, generation, dispatch, span]);
  const labels = useMemo(
    () => ({
      remaining: t("replay.remaining"),
      loadingTiles: t("replay.loadingTiles"),
      round: roundName(round, t, true),
      winds: game.names.map((_, seat) => seatWind(seat, round, t, true)),
    }),
    [t, game, round],
  );
  useEffect(() => {
    renderer.current?.update({
      state,
      event,
      viewSeat: seat,
      reveal,
      animateDraw,
      screen,
      labels,
      targets: targeting,
    });
  }, [
    generation,
    state,
    event,
    seat,
    reveal,
    animateDraw,
    screen,
    labels,
    targeting,
  ]);
  return {
    targets: targeting && targets?.screen === screen ? targets : null,
    failed,
    retry: () => {
      setFailed(false);
      setGeneration((value) => value + 1);
    },
  };
}

/** 対局全体で、1 つの席の列がいちばん長くなるときの幅。カメラを、対局の間は動かさずに済む。 */
function longestRow({ rounds }: Game): number {
  let longest = 0;
  for (const { tables } of rounds)
    for (const { players } of tables)
      for (const { melds } of players)
        longest = Math.max(longest, playerRowSpan(melds));
  return longest;
}
