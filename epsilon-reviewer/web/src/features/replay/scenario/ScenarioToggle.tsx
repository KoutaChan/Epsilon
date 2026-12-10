import { Split } from "lucide-react";
import { seatName } from "../../../language/format";
import { useLanguage } from "../../../language/LanguageProvider";
import type { Playback } from "../playback/usePlayback.ts";
import type { Scenario } from "./useScenario.ts";

/**
 * もしもを始める・終えるボタン。AI の候補の見出しの左に置く。押せないときは押せない理由を、押せるときはボタンの名前を
 * title に出す。
 */
export function ScenarioToggle({
  scenario,
  playback,
}: {
  scenario: Pick<Scenario, "active" | "available" | "canStart" | "toggle">;
  playback: Pick<Playback, "round" | "seat">;
}) {
  const { t } = useLanguage();
  const label = t("scenario.button");
  const reason =
    scenario.active || scenario.canStart
      ? undefined
      : scenario.available
        ? t("scenario.noTurn", {
            seat: seatName(playback.seat, playback.round, t),
          })
        : t("scenario.unavailableModel");
  return (
    <button
      className="em-scenario-toggle"
      aria-label={label}
      aria-pressed={scenario.active}
      disabled={!scenario.active && !scenario.canStart}
      title={reason ?? label}
      onClick={scenario.toggle}
    >
      <Split aria-hidden="true" />
      <span className="em-scenario-toggle-label">{label}</span>
    </button>
  );
}
