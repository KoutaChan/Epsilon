import { ArrowLeft, MoreHorizontal, Share2 } from "lucide-react";
import { useLanguage } from "../../language/useLanguage";
import { useSetting } from "../../settings/deviceSetting.ts";
import { playerNames } from "../../settings/settings.ts";
import { LanguageSelect, TableStyleSelect } from "../../ui/SettingSelects";
import { LossUnitSelect } from "../review/LossUnitSelect";
import { MatchStatistics } from "../review/Statistics";
import { useReplay } from "../ReplayContext.ts";
import type { PlaybackMenu } from "./usePlaybackMenu.ts";

function OptionToggle({
  label,
  checked,
  onChange,
}: {
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <label className="em-option-toggle">
      <span>{label}</span>
      <input
        className="em-option-check"
        type="checkbox"
        checked={checked}
        onChange={(event) => onChange(event.target.checked)}
      />
    </label>
  );
}

/** 再生の画面の設定のメニュー。解析の指標、見せ方の設定、この局の中の位置、共有と戻るのボタンを並べる。 */
export function OptionsMenu({ menu }: { menu: PlaybackMenu }) {
  const { t } = useLanguage();
  const { playback, elements, back, share } = useReplay();
  const [names, setNames] = useSetting(playerNames);
  const { game, round, index, reveal, dispatch } = playback;
  return (
    <details className="em-info" open={menu.open === "options"}>
      <summary
        ref={elements.control}
        onClick={menu.toggle("options")}
        aria-label={t("replay.options")}
      >
        <MoreHorizontal />
      </summary>
      <div className="em-info-content">
        <MatchStatistics />
        <OptionToggle
          label={t("replay.reveal")}
          checked={reveal}
          onChange={(reveal) => dispatch({ type: "reveal", reveal })}
        />
        <OptionToggle
          label={t("replay.hideNames")}
          checked={names === "hidden"}
          onChange={(hidden) => setNames(hidden ? "hidden" : "shown")}
        />
        <span className="em-position">
          {t("replay.positionValue", {
            current: index - round.first + 1,
            total: round.end - round.first,
          })}
        </span>
        <label className="em-seek-label" htmlFor="review-seek">
          {t("replay.position")}
        </label>
        <input
          id="review-seek"
          className="em-timeline"
          type="range"
          min={round.first}
          max={round.end - 1}
          value={index}
          onChange={(event) =>
            dispatch({ type: "go", index: Number(event.target.value) })
          }
        />
        <div className="em-option-selects">
          <LanguageSelect />
          <TableStyleSelect />
          <LossUnitSelect />
        </div>
        <p>
          {t("replay.modelName", {
            name: game.model.displayName,
            version: game.model.version,
          })}
        </p>
        <div className="em-review-actions">
          {share && (
            <button
              className="review-home-button"
              onClick={() => {
                menu.close();
                share();
              }}
            >
              <Share2 />
              {t("share.title")}
            </button>
          )}
          <button className="review-home-button" onClick={back.leave}>
            <ArrowLeft />
            {back.label}
          </button>
        </div>
        <p className="tile-credit">{t("replay.credit")}</p>
      </div>
    </details>
  );
}
