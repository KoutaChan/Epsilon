import { useRef } from "react";
import { useDismiss } from "../../ui/useDismiss";
import { useReplay } from "../ReplayContext.ts";
import { isTileSpot } from "./edit.ts";
import { NumberEditor } from "./NumberEditor";
import { TileEditor } from "./TileEditor";
import { useBesideSpot } from "./useBesideSpot.ts";
import { useEditing } from "./useEditing.ts";

/**
 * 選んだ所を編集する欄。横長の画面では、押した所のそばに吹き出しで浮かべる。縦の画面では、候補の一覧の場所に置く。
 * どちらも、編集の間は位置も大きさも変えない。欄の外を押すか Esc を押すと閉じる。
 */
export function ScenarioEditor() {
  const { screen } = useReplay();
  const { selection, select } = useEditing();
  const spot = selection!;
  const element = useRef<HTMLElement>(null);
  const place = useBesideSpot(element, spot, screen);
  const close = () => select(null);
  useDismiss(
    true,
    (target) =>
      element.current!.contains(target) ||
      target.closest("[data-scenario-key]") !== null,
    close,
    close,
  );
  return (
    <section
      ref={element}
      className="em-scenario-editor"
      style={
        screen.layout === "desktop"
          ? (place ?? { visibility: "hidden" })
          : undefined
      }
    >
      {isTileSpot(spot) ? (
        <TileEditor spot={spot} />
      ) : (
        <NumberEditor spot={spot} />
      )}
    </section>
  );
}
