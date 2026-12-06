import { useLanguage } from "../../../language/LanguageProvider";
import type { Scenario } from "../scenario/useScenario.ts";
import type { TableElements } from "../table/tableElements.ts";
import { JumpButtons } from "./JumpButtons";
import { OptionsMenu } from "./OptionsMenu";
import { RoundPicker } from "./RoundPicker";
import { SeatPicker } from "./SeatPicker";
import { TransportButtons } from "./TransportButtons";
import type { DecisionJumps } from "./useDecisionJumps.ts";
import type { Playback } from "./usePlayback.ts";
import { usePlaybackMenu } from "./usePlaybackMenu.ts";

/**
 * 再生の操作バー。局・視点・設定の 3 つのメニューと、戻る・再生・進む・もしものボタンを並べる。jumps を渡すと、
 * 見ている席の前後の悪手と、AI の最善と違う判断へ移るボタンも並べる。
 */
export function PlaybackControls({
  elements,
  playback,
  scenario,
  jumps,
  onBack,
  backLabel,
  onShare,
}: {
  elements: TableElements;
  playback: Playback;
  scenario: Scenario;
  jumps: DecisionJumps | null;
  onBack: () => void;
  backLabel: string;
  onShare: (() => void) | null;
}) {
  const { t } = useLanguage();
  const menu = usePlaybackMenu(elements, playback);
  return (
    <nav
      className="em-playback"
      ref={elements.playback}
      aria-label={t("replay.controls")}
      inert={playback.stage !== "table"}
    >
      <RoundPicker elements={elements} playback={playback} menu={menu} />
      <SeatPicker elements={elements} playback={playback} menu={menu} />
      {jumps && (
        <JumpButtons
          elements={elements}
          jumps={jumps}
          onJump={(mark) => {
            menu.dismiss();
            playback.dispatch({ type: "jump", ...mark });
          }}
        />
      )}
      <TransportButtons
        elements={elements}
        playback={playback}
        scenario={scenario}
        onAct={menu.dismiss}
      />
      <div className="em-playback-meta">
        <OptionsMenu
          elements={elements}
          playback={playback}
          menu={menu}
          onBack={onBack}
          backLabel={backLabel}
          onShare={onShare}
        />
      </div>
    </nav>
  );
}
