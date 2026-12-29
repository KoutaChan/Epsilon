import { Ruler } from "lucide-react";
import { useLanguage } from "../../language/useLanguage";
import { useSetting } from "../../settings/deviceSetting.ts";
import {
  LOSS_UNITS,
  lossUnit,
  type LossUnit,
} from "../../settings/settings.ts";
import { SettingSelect } from "../../ui/SettingSelects";
import { REWARD_FORMATS } from "../document/loss.ts";
import { useReplay } from "../ReplayContext.ts";

/**
 * 損失の単位を選ぶ。学んだ報酬を示さないモデルの解析では、モデルの出力の値のほかを選べないので、理由を添えて押せなく
 * する。
 */
export function LossUnitSelect() {
  const { t } = useLanguage();
  const { reward } = useReplay().playback.game.model;
  const [unit, setUnit] = useSetting(lossUnit);
  const names = {
    reward: REWARD_FORMATS[reward?.unit ?? "TENHOU_PT"].name,
    raw: "replay.lossUnitRaw",
  } as const satisfies Record<LossUnit, string>;
  return (
    <div className="loss-unit-control">
      <SettingSelect
        icon={Ruler}
        className="loss-unit-select"
        label={t("replay.lossUnit")}
        value={reward ? unit : "raw"}
        options={LOSS_UNITS.map((id) => ({ id, name: t(names[id]) }))}
        disabled={!reward}
        onSelect={setUnit}
      />
      {!reward && (
        <span className="loss-unit-note">
          {t("replay.lossUnitUnavailable")}
        </span>
      )}
    </div>
  );
}
