import { Check, ChevronDown } from "lucide-react";
import type { ReactNode } from "react";
import { roundName, seatName } from "../../language/format";
import { useLanguage } from "../../language/useLanguage";
import type { PlaybackAction } from "../document/playback.ts";
import { seatsFromDealer } from "../document/seats.ts";
import { useReplay } from "../ReplayContext.ts";
import { usePlayerName } from "../usePlayerName.ts";
import type { PlaybackMenu } from "./usePlaybackMenu.ts";

interface PickerOption {
  readonly key: number;
  readonly selected: boolean;
  /** 選んだときの再生の動き。 */
  readonly action: PlaybackAction;
  readonly content: ReactNode;
}

/**
 * 操作バーの、一覧から 1 つを選ぶメニュー。
 *
 * @param label ボタンの読み上げ
 * @param current ボタンに出す、今選んでいる物
 */
function Picker({
  kind,
  label,
  current,
  options,
  menu,
}: {
  kind: "round" | "seat";
  label: string;
  current: string;
  options: readonly PickerOption[];
  menu: PlaybackMenu;
}) {
  const { playback, elements } = useReplay();
  return (
    <details className={`em-${kind}-picker`} open={menu.open === kind}>
      <summary
        ref={elements.control}
        className={`em-${kind}-trigger`}
        aria-label={label}
        onClick={menu.toggle(kind)}
      >
        <span className={`em-${kind}-label`}>{current}</span>
        <ChevronDown />
      </summary>
      <div className={`em-${kind}-menu`}>
        {options.map(({ key, selected, action, content }) => (
          <button
            key={key}
            aria-pressed={selected}
            onClick={() => {
              playback.dispatch(action);
              menu.close();
            }}
          >
            {content}
            {selected && <Check />}
          </button>
        ))}
      </div>
    </details>
  );
}

/** 局を選ぶメニュー。対局の局を始めから順に並べる。 */
export function RoundPicker({ menu }: { menu: PlaybackMenu }) {
  const { t } = useLanguage();
  const { game, round } = useReplay().playback;
  return (
    <Picker
      kind="round"
      label={t("replay.chooseRound", { round: roundName(round, t) })}
      current={roundName(round, t, true)}
      menu={menu}
      options={game.rounds.map((entry) => ({
        key: entry.index,
        selected: entry === round,
        action: { type: "go", index: entry.first },
        content: (
          <span>
            {entry.honba > 0
              ? t("replay.roundHonba", {
                  round: roundName(entry, t),
                  honba: t("replay.honbaCount", { count: entry.honba }),
                })
              : roundName(entry, t)}
          </span>
        ),
      }))}
    />
  );
}

/** 見る席を選ぶメニュー。親から順に、風と名前を並べる。 */
export function SeatPicker({ menu }: { menu: PlaybackMenu }) {
  const { t } = useLanguage();
  const nameOf = usePlayerName();
  const { round, seat: viewed } = useReplay().playback;
  return (
    <Picker
      kind="seat"
      label={t("replay.chooseSeat", {
        seat: seatName(viewed, round, t),
        name: nameOf(viewed),
      })}
      current={seatName(viewed, round, t)}
      menu={menu}
      options={seatsFromDealer(round.dealer, round.seats).map((seat) => ({
        key: seat,
        selected: seat === viewed,
        action: { type: "seat", seat },
        content: (
          <>
            <span className="em-seat-option-wind">
              {seatName(seat, round, t)}
            </span>
            <span className="em-seat-option-name">{nameOf(seat)}</span>
          </>
        ),
      }))}
    />
  );
}
