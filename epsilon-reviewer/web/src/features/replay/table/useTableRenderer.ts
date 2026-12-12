import { useEffect, useMemo, useRef, useState } from "react";
import { roundName, windName } from "../../../language/format";
import { useLanguage } from "../../../language/LanguageProvider";
import type { Snapshot } from "../model/types.ts";
import type { Playback } from "../playback/usePlayback.ts";
import { scenarioPlace, uiScale } from "../screen/screenForm.ts";
import type { Screen } from "../screen/useScreen.ts";
import { createTableRenderer } from "./renderer/tableRenderer.ts";
import type { TableRenderer, TableTargets } from "./renderer/types.ts";
import { tableHost, type TableElements } from "./tableElements.ts";

/**
 * 卓の描画を作って局面を渡す。渡す局面は卓に描く局面で、もしもの写しのこともある。もしもの当たり判定を
 * 求めている間は、その形を描画から受け取る。
 */
export function useTableRenderer(
  elements: TableElements,
  playback: Playback,
  { form, frame }: Screen,
  { snapshot, targets }: { snapshot: Snapshot; targets: boolean },
) {
  const { t } = useLanguage();
  const { dispatch, rowWidth, round, event, seat, reveal, animateDraw } =
    playback;
  const [error, setError] = useState(false);
  const [generation, setGeneration] = useState(0);
  const [tableTargets, setTableTargets] = useState<TableTargets | null>(null);
  const renderer = useRef<TableRenderer | null>(null);
  const scale = uiScale(frame, form);
  const panelPlace = scenarioPlace(frame, form);
  const { left, right, top } = frame;
  useEffect(() => {
    const failed = (cause: unknown) => {
      console.error("The table renderer failed.", cause);
      setError(true);
      dispatch({ type: "pause" });
    };
    try {
      renderer.current = createTableRenderer(tableHost(elements), rowWidth, {
        onError: failed,
        onTargets: setTableTargets,
      });
    } catch (cause) {
      failed(cause);
    }
    return () => {
      renderer.current?.dispose();
      renderer.current = null;
      setTableTargets(null);
    };
  }, [elements, generation, dispatch, rowWidth]);
  const labels = useMemo(
    () => ({
      remaining: t("replay.remaining"),
      loadingTiles: t("replay.loadingTiles"),
      round: roundName(round, t, true),
      winds: [0, 1, 2, 3].map((wind) => windName(wind, t, true)),
    }),
    [t, round],
  );
  // 卓は、画面と同じ局面のオブジェクトをそのまま使って描く。対局の状態を React の DOM から読み取ることはしない。
  useEffect(() => {
    renderer.current?.update({
      snapshot,
      event,
      dealer: round.dealer,
      viewSeat: seat,
      reveal,
      animateDraw,
      form,
      uiScale: scale,
      scenarioPlace: panelPlace,
      bleed: { left, right, top },
      labels,
      targets,
    });
  }, [
    snapshot,
    event,
    round,
    seat,
    reveal,
    animateDraw,
    form,
    scale,
    panelPlace,
    left,
    right,
    top,
    labels,
    targets,
    generation,
  ]);
  return {
    /** もしもの当たり判定の形。当たり判定を求めていない間は null。 */
    targets: targets ? tableTargets : null,
    /** 描画が失敗したか。 */
    error,
    /** 描画を作り直す。 */
    retry: () => {
      setError(false);
      setGeneration((value) => value + 1);
    },
  };
}
