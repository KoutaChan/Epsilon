import { roundName } from "../../language/format";
import { useLanguage } from "../../language/useLanguage";
import { Tile, tileName } from "../../ui/Tile";
import { describeEvent } from "../document/events.ts";
import { useReplay } from "../ReplayContext.ts";
import { usePlayerName } from "../usePlayerName.ts";

/** 直近の行動として並べる件数。 */
const RECENT = 3;

/** 今の位置の行動を、画面には出さずに読み上げる。 */
export function CurrentEvent() {
  const { t } = useLanguage();
  const nameOf = usePlayerName();
  const { round, position, sees } = useReplay().playback;
  const { seat, action, tiles } = describeEvent(round, position, sees);
  const label =
    seat < 0
      ? t(action)
      : t("event.description", { name: nameOf(seat), action: t(action) });
  return (
    <span className="em-current em-sr-only" aria-live="polite">
      {t("replay.current", {
        round: roundName(round, t),
        event: [label, ...tiles.map((tile) => tileName(tile, t))].join(
          t("replay.separator"),
        ),
      })}
    </span>
  );
}

/** この局の、今の位置までの直近の行動の一覧。 */
export function RecentEvents() {
  const { t } = useLanguage();
  const nameOf = usePlayerName();
  const { game, round, index, seat: viewer, sees } = useReplay().playback;
  const first = Math.max(round.first, index - RECENT + 1);
  return (
    <>
      <div className="em-review-heading">
        <h2>{t("replay.recent")}</h2>
        <span>{t("replay.perspective", { name: nameOf(viewer) })}</span>
      </div>
      <ol className="em-review-list em-recent-events">
        {game.positions.slice(first, index + 1).map((position, offset) => {
          const { seat, action, tiles } = describeEvent(round, position, sees);
          return (
            <li
              key={first + offset}
              className="em-review-row em-review-action em-event-row"
            >
              <div className="em-review-copy">
                {seat >= 0 && (
                  <span className="em-event-player" title={nameOf(seat)}>
                    {nameOf(seat)}
                  </span>
                )}
                <span className="em-choice-name">{t(action)}</span>
              </div>
              {tiles.length > 0 && (
                <div className="em-choice-tiles">
                  {tiles.map((tile, index) => (
                    <Tile tile={tile} key={index} />
                  ))}
                </div>
              )}
            </li>
          );
        })}
      </ol>
    </>
  );
}
