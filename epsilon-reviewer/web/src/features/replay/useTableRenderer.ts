import { DESKTOP_REFERENCE_WIDTH } from "./renderer/tableMetrics.ts";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { roundName, windName } from "../../language/format";
import { useLanguage } from "../../language/LanguageProvider";
import type { Snapshot } from "./model/types.ts";
import { createTableRenderer } from "./renderer/tableRenderer.ts";
import type { Layout, TableRenderer, TableTargets } from "./renderer/types.ts";
import { tableHost, type TableElements } from "./tableElements.ts";
import { useTableStyle } from "./tableStyle.ts";
import type { Playback } from "./usePlayback.ts";

export interface Viewport {
  readonly width: number;
  readonly height: number;
}

/** 幅 680px 以下で縦長なら縦、高さ 540px 以下で横長なら横、それ以外は PC の配置にする。 */
function layoutOf({ width, height }: Viewport): Layout {
  return width <= 680 && height > width
    ? "portrait"
    : height <= 540 && width > height
      ? "landscape"
      : "desktop";
}

/**
 * 画面の大きさを測って配置を決め、卓の描画を作って局面を渡す。渡す局面は卓に描く局面で、もしもの写しの
 * こともある。もしもの当たり判定を求めている間は、その形を描画から受け取る。
 */
export function useTableRenderer(
  elements: TableElements,
  playback: Playback,
  { snapshot, targets }: { snapshot: Snapshot; targets: boolean },
) {
  const { t } = useLanguage();
  const { dispatch, rowWidth, round, event, seat, reveal, animateDraw } =
    playback;
  const [viewport, setViewport] = useState<Viewport>(() => ({
    width: window.innerWidth,
    height: window.innerHeight,
  }));
  const [error, setError] = useState(false);
  const [generation, setGeneration] = useState(0);
  const [tableTargets, setTableTargets] = useState<TableTargets | null>(null);
  const renderer = useRef<TableRenderer | null>(null);
  const layout = layoutOf(viewport);
  const [tableStyle] = useTableStyle();
  const sidebar = layout === "desktop" && tableStyle === "sidebar";
  const uiScale = viewport.width / DESKTOP_REFERENCE_WIDTH;
  useLayoutEffect(() => {
    const element = elements.root.current!;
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
  }, [elements]);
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
      draw: t("replay.draw"),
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
      layout,
      sidebar,
      uiScale,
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
    layout,
    sidebar,
    uiScale,
    labels,
    targets,
    generation,
  ]);
  return {
    viewport,
    layout,
    /**
     * PC の画面で、AI の候補と再生の操作を卓の右の欄に置くか（Sidebar の見せ方）。置かないときは、候補欄を卓の左に
     * 重ね、操作バーを手牌の下に置く（Modern）。
     */
    sidebar,
    /** もしもの当たり判定の形。当たり判定を求めていない間は null。 */
    targets: targets ? tableTargets : null,
    error,
    retry: () => {
      setError(false);
      setGeneration((value) => value + 1);
    },
  };
}
