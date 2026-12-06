import { PanelRight } from "lucide-react";
import type { MessageKey } from "../../language/catalog";
import { useLanguage } from "../../language/LanguageProvider";
import { TABLE_STYLES, useTableStyle, type TableStyle } from "./tableStyle.ts";

/** 卓の見せ方ごとの、選択肢に出す名前。 */
const STYLE_NAMES = {
  sidebar: "replay.tableStyleSidebar",
  modern: "replay.tableStyleModern",
} as const satisfies Record<TableStyle, MessageKey>;

/** PC の画面の卓の見せ方を選ぶ。言語の選択と同じ形で、ヘッダーと再生の設定メニューに置く。 */
export function TableStyleSelect() {
  const { t } = useLanguage();
  const [style, setStyle] = useTableStyle();
  return (
    <label className="language-select table-style-select">
      <PanelRight aria-hidden="true" />
      <select
        value={style}
        aria-label={t("replay.tableStyle")}
        onChange={(event) => setStyle(event.target.value as TableStyle)}
      >
        {TABLE_STYLES.map((entry) => (
          <option key={entry} value={entry}>
            {t(STYLE_NAMES[entry])}
          </option>
        ))}
      </select>
    </label>
  );
}
