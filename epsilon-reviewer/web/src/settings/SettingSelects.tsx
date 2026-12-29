import type { RankReward } from "@epsilon-reviewer/protocol/model";
import { Languages, PanelRight, Ruler, type LucideIcon } from "lucide-react";
import { useState } from "react";
import { errorKey, languages } from "../language/catalog";
import { useLanguage } from "../language/useLanguage";
import { REWARD_FORMATS } from "../replay/document/loss.ts";
import { useSetting } from "./deviceSetting.ts";
import {
  LOSS_UNITS,
  lossUnit,
  TABLE_STYLES,
  tableStyle,
  type LossUnit,
  type TableStyle,
} from "./settings.ts";

/** 設定 1 つを選ぶ欄。見出しの代わりにアイコンを置き、ヘッダーと再生の設定のメニューで同じ形にする。 */
function SettingSelect<T extends string>({
  icon: Icon,
  className = "",
  label,
  value,
  options,
  disabled = false,
  onSelect,
}: {
  icon: LucideIcon;
  className?: string;
  label: string;
  value: T;
  options: readonly { value: T; name: string }[];
  disabled?: boolean;
  onSelect: (value: T) => void;
}) {
  return (
    <label className={`language-select ${className}`}>
      <Icon aria-hidden="true" />
      <select
        value={value}
        disabled={disabled}
        aria-label={label}
        onChange={(event) => onSelect(event.target.value as T)}
      >
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.name}
          </option>
        ))}
      </select>
    </label>
  );
}

const LANGUAGE_OPTIONS = languages.map(({ id, name }) => ({ value: id, name }));

export function LanguageSelect() {
  const { language, setLanguage, t } = useLanguage();
  const [error, setError] = useState<unknown>(null);
  return (
    <div className="language-control">
      <SettingSelect
        icon={Languages}
        label={t("language.label")}
        value={language}
        options={LANGUAGE_OPTIONS}
        onSelect={(id) => {
          setError(null);
          setLanguage(id).catch(setError);
        }}
      />
      {error !== null && <span role="alert">{t(errorKey(error))}</span>}
    </div>
  );
}

const STYLE_NAMES = {
  sidebar: "replay.tableStyleSidebar",
  modern: "replay.tableStyleModern",
} as const satisfies Record<TableStyle, string>;

/** PC の画面の卓の見せ方を選ぶ。 */
export function TableStyleSelect() {
  const { t } = useLanguage();
  const [style, setStyle] = useSetting(tableStyle);
  return (
    <SettingSelect
      icon={PanelRight}
      className="table-style-select"
      label={t("replay.tableStyle")}
      value={style}
      options={TABLE_STYLES.map((value) => ({
        value,
        name: t(STYLE_NAMES[value]),
      }))}
      onSelect={setStyle}
    />
  );
}

/**
 * 損失の出し方を選ぶ。学んだ報酬を示さないモデルの解析ではモデルの出力の値だけを出せるので、選べなくして理由を添える。
 *
 * @param reward 開いている解析のモデルが学んだ報酬
 */
export function LossUnitSelect({ reward }: { reward: RankReward | undefined }) {
  const { t } = useLanguage();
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
        options={LOSS_UNITS.map((value) => ({ value, name: t(names[value]) }))}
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
