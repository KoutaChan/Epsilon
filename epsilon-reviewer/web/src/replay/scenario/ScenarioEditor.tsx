import type { TableState } from "@epsilon-reviewer/protocol/result";
import { X } from "lucide-react";
import {
  Fragment,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import type { MessageKey } from "../../language/catalog";
import { seatName } from "../../language/format";
import { useLanguage } from "../../language/useLanguage";
import { Tile, tileName } from "../../ui/Tile";
import { useDismiss } from "../../ui/useDismiss";
import { useReplay } from "../ReplayContext.ts";
import { usePlayerName } from "../usePlayerName.ts";
import {
  isTileSpot,
  numberAt,
  restore,
  riverTile,
  spotKey,
  tileAt,
  withNumber,
  withRiverTile,
  withTile,
  type NumberSpot,
  type RiverSpot,
  type Spot,
  type TileSpot,
} from "./edit.ts";
import {
  canRestore,
  numberRange,
  nukiRange,
  tileChoices,
  type NukiReason,
  type TileChoice,
} from "./limits.ts";

/** 吹き出しと押した所との間隔（px）。 */
const GAP = 12;
/** 吹き出しと画面の縁との最小の間隔（px）。 */
const MARGIN = 8;

const NUKI_REASONS: Readonly<Record<NukiReason, MessageKey>> = {
  noDraw: "scenario.nukiReasonNoDraw",
  full: "scenario.nukiReasonFull",
  wall: "scenario.nukiReasonWall",
  reserved: "scenario.nukiReasonReserved",
  response: "scenario.nukiReasonResponse",
};

/** 選んだ所の編集の中身を、編集している局面と一緒に渡す。 */
function useEditing() {
  const editing = useReplay().scenario.editing!;
  return { ...editing, original: editing.base.table };
}

/**
 * 選んだ所を編集する欄。横長の画面では、押した所のそばに吹き出しで浮かべる。縦の画面では、候補の一覧の場所に置く。欄の
 * 外を押すか Esc を押すと閉じる。
 */
export function ScenarioEditor() {
  const { screen } = useReplay();
  const { selection, select } = useEditing();
  const spot = selection!;
  const element = useRef<HTMLElement>(null);
  const floating = screen.layout === "desktop";
  const place = useBesideSpot(element, spot, floating);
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
      data-floating={floating}
      data-placed={!floating || place !== null}
      style={floating && place ? place : undefined}
    >
      {isTileSpot(spot) ? (
        <TileEditor spot={spot} />
      ) : (
        <NumberEditor spot={spot} />
      )}
    </section>
  );
}

interface Place {
  readonly left: number;
  readonly top: number;
}

/**
 * 吹き出しを、押した所のそばに、画面からはみ出さないように置く所。手牌は横一列に並ぶので上に、ほかは右に置き、右に
 * 入らなければ左に置く。位置が決まるまでは null。
 */
function useBesideSpot(
  editor: { readonly current: HTMLElement | null },
  spot: Spot,
  floating: boolean,
): Place | null {
  const [place, setPlace] = useState<Place | null>(null);
  // 中身が変わると吹き出しの大きさも変わるので、描くたびに測り直す。
  useLayoutEffect(() => {
    if (!floating) return;
    const {
      offsetWidth: width,
      offsetHeight: height,
      offsetParent,
    } = editor.current!;
    const frame = offsetParent!.getBoundingClientRect();
    const target = offsetParent!
      .querySelector(`[data-scenario-key="${spotKey(spot)}"]`)
      ?.getBoundingClientRect();
    if (!target) return;
    const within = (value: number, size: number, limit: number) =>
      Math.max(MARGIN, Math.min(limit - size - MARGIN, value));
    const x = target.left - frame.left;
    const y = target.top - frame.top;
    const right = x + target.width + GAP;
    const next =
      spot.kind === "hand"
        ? {
            left: within(x + (target.width - width) / 2, width, frame.width),
            top: within(y - GAP - height, height, frame.height),
          }
        : {
            left:
              right + width <= frame.width - MARGIN
                ? right
                : Math.max(MARGIN, x - GAP - width),
            top: within(y + (target.height - height) / 2, height, frame.height),
          };
    if (place?.left !== next.left || place.top !== next.top) setPlace(next);
  });
  return place;
}

/** 編集の欄に共通の枠。上に見出し・元の値・閉じるボタンを、いちばん下に「元に戻す」ボタンを置く。 */
function EditorFrame({
  spot,
  title,
  was,
  children,
}: {
  spot: Spot;
  title: string;
  /** 元の値。 */
  was: string;
  children: ReactNode;
}) {
  const { t } = useLanguage();
  const { base, table, original, select, change } = useEditing();
  const edited = useReplay().scenario.changed.has(spotKey(spot));
  return (
    <>
      <div className="em-scenario-editor-head">
        <strong>{title}</strong>
        <span className="em-scenario-was">
          {t("scenario.was", { value: was })}
        </span>
        <button
          className="em-scenario-close"
          aria-label={t("scenario.close")}
          title={t("scenario.close")}
          onClick={() => select(null)}
        >
          <X aria-hidden="true" />
        </button>
      </div>
      {children}
      <button
        className="em-scenario-restore"
        disabled={!edited || !canRestore(base, table, spot)}
        onClick={() => change(restore(table, original, spot))}
      >
        {t("scenario.restore")}
      </button>
    </>
  );
}

/** 牌を一覧から選び直す。選んだら閉じる。 */
function TileEditor({ spot }: { spot: TileSpot }) {
  const { t } = useLanguage();
  const { base, table, original, select, change } = useEditing();
  const title = useTileTitle(spot);
  const style = useDiscardStyle();
  const before = tileName(tileAt(original, spot), t);
  return (
    <EditorFrame
      spot={spot}
      title={title}
      was={
        spot.kind === "river"
          ? t("scenario.tileStyle", {
              tile: before,
              style: style(riverTile(original, spot).tsumogiri === true),
            })
          : before
      }
    >
      {/* 自分の打牌が手出しかツモ切りかは、その牌が配牌とツモのどちらで来たかで決まるので、変えさせない。 */}
      {spot.kind === "river" && spot.seat !== base.seat && (
        <DiscardStyle spot={spot} />
      )}
      <div
        className="em-scenario-palette"
        role="group"
        aria-label={t("scenario.palette")}
      >
        {tileChoices(base, table, spot).map((row, index) => (
          <div key={index} className="em-scenario-palette-row">
            {row.map((choice) => (
              <PaletteTile
                key={choice.tile}
                {...choice}
                onPick={() => {
                  change(withTile(table, spot, choice.tile));
                  select(null);
                }}
              />
            ))}
          </div>
        ))}
      </div>
    </EditorFrame>
  );
}

function useDiscardStyle(): (tsumogiri: boolean) => string {
  const { t } = useLanguage();
  return (tsumogiri) =>
    t(tsumogiri ? "scenario.tsumogiri" : "scenario.tedashi");
}

function useTileTitle(spot: TileSpot): string {
  const { t } = useLanguage();
  const nameOf = usePlayerName();
  const { original, handOrigins } = useEditing();
  switch (spot.kind) {
    case "river": {
      const title = t("scenario.turn", {
        name: nameOf(spot.seat),
        turn: spot.index + 1,
      });
      return riverTile(original, spot).riichi
        ? t("scenario.withRiichi", {
            title,
            riichi: t("scenario.riichiTile"),
          })
        : title;
    }
    case "dora":
      return original.dora.length > 1
        ? t("scenario.doraNumbered", { number: spot.index + 1 })
        : t("scenario.dora");
    // 手牌は、今の並びで何枚目かを出す。
    case "hand": {
      const position = handOrigins.indexOf(spot.index);
      return position < 0
        ? t("scenario.drawTile")
        : t("scenario.handTile", { number: position + 1 });
    }
  }
}

/** 他家の打牌の、手出しとツモ切りの切り替え。 */
function DiscardStyle({ spot }: { spot: RiverSpot }) {
  const { t } = useLanguage();
  const { table, change } = useEditing();
  const style = useDiscardStyle();
  const tile = riverTile(table, spot);
  return (
    <div
      className="em-scenario-segment"
      role="group"
      aria-label={t("scenario.discardStyle")}
    >
      {[false, true].map((tsumogiri) => (
        <button
          key={String(tsumogiri)}
          aria-pressed={(tile.tsumogiri === true) === tsumogiri}
          onClick={() =>
            change(
              withRiverTile(table, spot, {
                ...tile,
                tsumogiri: tsumogiri || undefined,
              }),
            )
          }
        >
          {style(tsumogiri)}
        </button>
      ))}
    </div>
  );
}

function PaletteTile({
  tile,
  visible,
  current,
  full,
  onPick,
}: TileChoice & { onPick: () => void }) {
  const { t } = useLanguage();
  const name = tileName(tile, t);
  const label = current
    ? t("scenario.tileCurrent", { tile: name })
    : full
      ? t("scenario.tileFull", { tile: name })
      : t("scenario.tileVisible", { tile: name, count: visible });
  return (
    <button
      className="em-scenario-tile"
      aria-pressed={current}
      disabled={full}
      aria-label={label}
      title={label}
      onClick={onPick}
    >
      <Tile tile={tile} />
    </button>
  );
}

/** 数の所ごとの見出しと、増減のボタンの幅。score のほかは 1 ずつ増減する。 */
function NumberEditor({ spot }: { spot: NumberSpot }) {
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

/** 残りの北の数と、これより増やせないか減らせない理由。 */
function NukiHint({ table, seat }: { table: TableState; seat: number }) {
  const { t } = useLanguage();
  const { free, reason } = nukiRange(useEditing().base, table, seat);
  return (
    <div className="em-scenario-hint">
      {t("scenario.nukiRemaining", { count: free })}
      {reason && (
        <span className="em-scenario-hint-reason">
          {t(NUKI_REASONS[reason])}
        </span>
      )}
    </div>
  );
}
