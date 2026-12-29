import { useEffect } from "react";
import { api } from "../client/platform";
import { deviceSetting, useSetting } from "../settings/deviceSetting.ts";
import {
  isLanguage,
  languages,
  translator,
  type Translate,
} from "./catalog.ts";

const setting = deviceSetting(
  "language",
  languages.map(({ id }) => id),
  "ja",
);

export interface LanguageState {
  /** 今の言語の id。Intl の書式のロケールにもそのまま使える。 */
  language: string;
  t: Translate;
  /** 言語を切り替える。デスクトップ版は設定に保存してから切り替え、保存に失敗したら Promise を reject する。 */
  setLanguage(id: string): Promise<void>;
}

export function useLanguage(): LanguageState {
  const [language] = useSetting(setting);
  return { language, t: translator(language), setLanguage };
}

async function setLanguage(id: string): Promise<void> {
  await api.desktop?.setLanguage(id);
  setting.write(id);
}

/** 今の言語を、文書の言語とウィンドウの題名に写す。デスクトップ版では、始めにデスクトップの設定の言語へ切り替える。 */
export function useDocumentLanguage(): void {
  const { language, t } = useLanguage();
  useEffect(() => {
    document.documentElement.lang = language;
    document.title = t("app.title");
  }, [language, t]);
  useEffect(() => {
    api.desktop?.settings().then(
      (desktop) => {
        if (isLanguage(desktop.language)) setting.write(desktop.language);
      },
      (error: unknown) =>
        console.error("Could not read the desktop language setting.", error),
    );
  }, []);
}
