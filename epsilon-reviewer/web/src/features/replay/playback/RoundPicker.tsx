import { Check, ChevronDown } from "lucide-react";
import { roundName } from "../../../language/format";
import { useLanguage } from "../../../language/LanguageProvider";
import type { TableElements } from "../table/tableElements.ts";
import type { Playback } from "./usePlayback.ts";
import type { PlaybackMenu } from "./usePlaybackMenu.ts";

/** 局を選ぶメニュー。ボタンには今の局を出し、一覧には対局の局を始めから順に並べる。 */
export function RoundPicker({
  elements,
  playback,
  menu,
}: {
  elements: TableElements;
  playback: Playback;
  menu: PlaybackMenu;
}) {
  const { t } = useLanguage();
  const { model, round, roundIndex, dispatch } = playback;
  return (
    <details className="em-round-picker" open={menu.open === "round"}>
      <summary
        ref={elements.control}
        className="em-round-trigger"
        onClick={menu.toggle("round")}
        aria-label={t("replay.chooseRound", { round: roundName(round, t) })}
      >
        <span className="em-round-label">{roundName(round, t, true)}</span>
        <ChevronDown />
      </summary>
      <div className="em-round-menu">
        {model.rounds.map((entry) => (
          <button
            key={entry.index}
            aria-pressed={entry.index === roundIndex}
            onClick={() => {
              dispatch({ type: "round", index: entry.index });
              menu.close();
            }}
          >
            <span>
              {entry.honba > 0
                ? t("replay.roundHonba", {
                    round: roundName(entry, t),
                    honba: t("replay.honbaCount", { count: entry.honba }),
                  })
                : roundName(entry, t)}
            </span>
            {entry.index === roundIndex && <Check />}
          </button>
        ))}
      </div>
    </details>
  );
}
