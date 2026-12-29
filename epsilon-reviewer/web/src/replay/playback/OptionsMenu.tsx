import { ArrowLeft, MoreHorizontal, Share2 } from "lucide-react";
import { useLanguage } from "../../language/useLanguage";
import { useSetting } from "../../settings/deviceSetting.ts";
import { playerNames } from "../../settings/settings.ts";
import {
  LanguageSelect,
  LossUnitSelect,
  TableStyleSelect,
} from "../../settings/SettingSelects";
import { DecisionStats } from "../review/DecisionStats";
import type { TableElements } from "../table/tableElements.ts";
import type { Playback } from "./usePlayback.ts";
import type { PlaybackMenu } from "./usePlaybackMenu.ts";

/**
 * 再生の画面の設定メニュー。見ている席の解析の指標、全員の手牌の表示、対局者の名前を隠す設定、再生の位置、言語、
 * 卓の表示、損失の出し方、モデル、共有のボタン、戻るボタンを並べる。
 */
export function OptionsMenu({
  elements,
  playback,
  menu,
  onBack,
  backLabel,
  onShare,
}: {
  elements: TableElements;
  playback: Playback;
  menu: PlaybackMenu;
  onBack: () => void;
  backLabel: string;
  onShare: (() => void) | null;
}) {
  const { t } = useLanguage();
  const [names, setNames] = useSetting(playerNames);
  const { model, stepIndex, last, reveal, dispatch } = playback;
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
        <DecisionStats playback={playback} />
        <label className="em-option-toggle">
          <span>{t("replay.reveal")}</span>
          <input
            className="em-option-check"
            type="checkbox"
            checked={reveal}
            onChange={(event) =>
              dispatch({ type: "reveal", reveal: event.target.checked })
            }
          />
        </label>
        <label className="em-option-toggle">
          <span>{t("replay.hideNames")}</span>
          <input
            className="em-option-check"
            type="checkbox"
            checked={names === "hidden"}
            onChange={(event) =>
              setNames(event.target.checked ? "hidden" : "shown")
            }
          />
        </label>
        <span className="em-position">
          {t("replay.positionValue", {
            current: stepIndex + 1,
            total: last + 1,
          })}
        </span>
        <label className="em-seek-label" htmlFor="review-seek">
          {t("replay.position")}
        </label>
        <input
          id="review-seek"
          className="em-timeline"
          type="range"
          min="0"
          max={last}
          step="1"
          value={stepIndex}
          onChange={(event) =>
            dispatch({ type: "seek", index: Number(event.target.value) })
          }
        />
        <div className="em-option-selects">
          <LanguageSelect />
          <TableStyleSelect />
          <LossUnitSelect reward={model.model.reward} />
        </div>
        <p>
          {t("replay.modelName", {
            name: model.model.displayName,
            version: model.model.version,
          })}
        </p>
        <div className="em-review-actions">
          {onShare && (
            <button
              className="review-home-button"
              onClick={() => {
                menu.close();
                onShare();
              }}
            >
              <Share2 />
              {t("share.title")}
            </button>
          )}
          <button className="review-home-button" onClick={onBack}>
            <ArrowLeft />
            {backLabel}
          </button>
        </div>
        <p className="tile-credit">{t("replay.credit")}</p>
      </div>
    </details>
  );
}
