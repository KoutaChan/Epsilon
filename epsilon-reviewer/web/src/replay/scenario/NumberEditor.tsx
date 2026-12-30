import type { TableState } from "@epsilon-reviewer/protocol/result";
import { Fragment } from "react";
import type { MessageKey } from "../../language/catalog";
import { seatName } from "../../language/format";
import { useLanguage } from "../../language/useLanguage";
import { useReplay } from "../ReplayContext.ts";
import { usePlayerName } from "../usePlayerName.ts";
import { numberAt, withNumber, type NumberSpot } from "./edit.ts";
import { EditorFrame } from "./EditorFrame";
import { numberRange, nukiRange, type NukiReason } from "./limits.ts";
import { useEditing } from "./useEditing.ts";

const NUKI_REASONS: Readonly<Record<NukiReason, MessageKey>> = {
  noDraw: "scenario.nukiReasonNoDraw",
  full: "scenario.nukiReasonFull",
  wall: "scenario.nukiReasonWall",
  reserved: "scenario.nukiReasonReserved",
  response: "scenario.nukiReasonResponse",
};

/** 数を増減する。点数は 100 点と 1,000 点、ほかは 1 ずつ。 */
export function NumberEditor({ spot }: { spot: NumberSpot }) {
  const { t, language } = useLanguage();
  const nameOf = usePlayerName();
  const { round } = useReplay().playback;
  const { base, table, original, change } = useEditing();
  const { min, max } = numberRange(base, table, spot);
  const now = numberAt(table, spot);
  const before = numberAt(original, spot);
  const owner = (seat: number) => ({
    name: nameOf(seat),
    seat: seatName(seat, round, t),
  });
  const number = (value: number) => value.toLocaleString(language);
  const step = (delta: number) => {
    const amount = number(Math.abs(delta));
    const down = delta < 0;
    return (
      <button
        aria-label={t(down ? "scenario.decrease" : "scenario.increase", {
          amount,
        })}
        disabled={down ? now <= min : now >= max}
        onClick={() =>
          change(
            withNumber(table, spot, Math.min(max, Math.max(min, now + delta))),
          )
        }
      >
        {t(down ? "scenario.minus" : "scenario.plus", { amount })}
      </button>
    );
  };
  const value = <span className="em-scenario-number">{number(now)}</span>;
  if (spot.kind === "score")
    return (
      <EditorFrame
        spot={spot}
        title={t("scenario.score", owner(spot.seat))}
        was={number(before)}
      >
        {value}
        <div className="em-scenario-steps">
          {[-1000, -100, 100, 1000].map((delta) => (
            <Fragment key={delta}>{step(delta)}</Fragment>
          ))}
        </div>
      </EditorFrame>
    );
  return (
    <EditorFrame
      spot={spot}
      title={
        spot.kind === "nuki"
          ? t("scenario.nuki", owner(spot.seat))
          : t(`scenario.${spot.kind}`)
      }
      was={
        spot.kind === "nuki"
          ? t("scenario.nukiCount", { count: before })
          : number(before)
      }
    >
      <div className="em-scenario-steps">
        {step(-1)}
        {value}
        {step(1)}
      </div>
      {spot.kind === "nuki" && <NukiHint table={table} seat={spot.seat} />}
    </EditorFrame>
  );
}

/**
 * 残りの北の数と、これより増やせないか減らせない理由。増減するたびに欄の大きさが変わらないように、理由の場所は、無い
 * ときもいちばん長い文の分だけ空けておく。
 */
function NukiHint({ table, seat }: { table: TableState; seat: number }) {
  const { t } = useLanguage();
  const { free, reason } = nukiRange(useEditing().base, table, seat);
  return (
    <div className="em-scenario-hint">
      {t("scenario.nukiRemaining", { count: free })}
      <div>
        {Object.entries(NUKI_REASONS).map(([key, message]) => (
          <span key={key} data-shown={key === reason}>
            {t(message)}
          </span>
        ))}
      </div>
    </div>
  );
}
