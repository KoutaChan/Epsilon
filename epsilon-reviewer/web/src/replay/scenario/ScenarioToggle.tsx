import { Split } from "lucide-react";
import { seatName } from "../../language/format";
import { useLanguage } from "../../language/useLanguage";
import { useReplay } from "../ReplayContext.ts";

/** もしもを始める・終えるボタン。押せないときは、その理由を title に出す。 */
export function ScenarioToggle() {
  const { t } = useLanguage();
  const { playback, scenario } = useReplay();
  const { active, available, hasDecision, toggle } = scenario;
  const enabled = active || (available && hasDecision);
  const label = t("scenario.button");
  const title = enabled
    ? label
    : available
      ? t("scenario.noTurn", {
          seat: seatName(playback.seat, playback.round, t),
        })
      : t("scenario.unavailableModel");
  return (
    <button
      className="em-scenario-toggle"
      aria-label={label}
      aria-pressed={active}
      disabled={!enabled}
      title={title}
      onClick={toggle}
    >
      <Split aria-hidden="true" />
      <span className="em-scenario-toggle-label">{label}</span>
    </button>
  );
}
