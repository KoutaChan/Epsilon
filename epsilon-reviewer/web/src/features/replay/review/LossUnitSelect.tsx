import { Ruler } from "lucide-react";
import type { RankReward, RewardUnit } from "@epsilon-reviewer/protocol/model";
import type { MessageKey } from "../../../language/catalog";
import { useLanguage } from "../../../language/LanguageProvider";
import { LOSS_UNITS, type LossUnit } from "../model/lossFormat.ts";
import { useLossUnit } from "./lossUnit.ts";

/** 報酬の単位ごとの、選択肢に出す名前。 */
const REWARD_NAMES = {
  TENHOU_PT: "replay.lossUnitTenhouPt",
  RANK: "replay.lossUnitRank",
} as const satisfies Record<RewardUnit, MessageKey>;

/**
 * 損失の出し方（モデルが学んだ報酬の単位か、従来の値）を選ぶ。報酬のあるモデルの解析を開いているときだけ選べる。
 * 報酬の無いモデルでは、従来の値で出すことと、その理由を出す。
 *
 * @param reward 開いている解析のモデルが学んだ報酬
 */
export function LossUnitSelect({ reward }: { reward: RankReward | undefined }) {
  const { t } = useLanguage();
  const [lossUnit, setLossUnit] = useLossUnit();
  const names: Record<LossUnit, MessageKey> = {
    reward: REWARD_NAMES[reward?.unit ?? "TENHOU_PT"],
    raw: "replay.lossUnitRaw",
  };
  return (
    <div className="loss-unit-control">
      <label className="language-select loss-unit-select">
        <Ruler aria-hidden="true" />
        <select
          value={reward ? lossUnit : "raw"}
          disabled={!reward}
          aria-label={t("replay.lossUnit")}
          onChange={(event) => setLossUnit(event.target.value as LossUnit)}
        >
          {LOSS_UNITS.map((entry) => (
            <option key={entry} value={entry}>
              {t(names[entry])}
            </option>
          ))}
        </select>
      </label>
      {!reward && (
        <span className="loss-unit-note">
          {t("replay.lossUnitUnavailable")}
        </span>
      )}
    </div>
  );
}
