import { Languages, PanelRight, type LucideIcon } from "lucide-react";
import { useState } from "react";
import { languages } from "../language/catalog.ts";
import { errorText } from "../language/format.ts";
import { useLanguage } from "../language/useLanguage";
import { useSetting } from "../settings/deviceSetting.ts";
import {
  TABLE_STYLES,
  tableStyle,
  type TableStyle,
} from "../settings/settings.ts";

/** 設定 1 つを選ぶ欄。見出しの代わりにアイコンを置く。 */
export function SettingSelect<T extends string>({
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
  options: readonly { readonly id: T; readonly name: string }[];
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
        {options.map(({ id, name }) => (
          <option key={id} value={id}>
            {name}
          </option>
        ))}
      </select>
    </label>
  );
}

export function LanguageSelect() {
  const { language, setLanguage, t } = useLanguage();
  const [error, setError] = useState<unknown>(null);
  return (
    <div className="language-control">
      <SettingSelect
        icon={Languages}
        label={t("language.label")}
        value={language}
        options={languages}
        onSelect={(id) => {
          setError(null);
          setLanguage(id).catch(setError);
        }}
      />
      {error !== null && <span role="alert">{errorText(error, t)}</span>}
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
      options={TABLE_STYLES.map((id) => ({ id, name: t(STYLE_NAMES[id]) }))}
      onSelect={setStyle}
    />
  );
}
