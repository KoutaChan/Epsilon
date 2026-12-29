import { useEffect } from "react";
import { client } from "../client/platform";
import { deviceSetting, useSetting } from "../settings/deviceSetting.ts";
import { languages, translator, type Translate } from "./catalog.ts";

const LANGUAGE_IDS = languages.map(({ id }) => id);
const setting = deviceSetting("language", LANGUAGE_IDS, "ja");

export interface LanguageState {
  /** 今の言語の id。Intl の書式のロケールにもそのまま使える。 */
  readonly language: string;
  readonly t: Translate;
  /** 言語を切り替える。デスクトップ版では先に設定へ保存し、保存できなければ切り替えずに reject する。 */
  setLanguage(id: string): Promise<void>;
}

export function useLanguage(): LanguageState {
  const [language] = useSetting(setting);
  return { language, t: translator(language), setLanguage };
}

async function setLanguage(id: string): Promise<void> {
  await client.desktop?.setLanguage(id);
  setting.write(id);
}

/** 今の言語を、文書の言語とウィンドウの題名に写す。デスクトップ版では、始めに設定の言語へ切り替える。 */
export function useDocumentLanguage(): void {
  const { language, t } = useLanguage();
  useEffect(() => {
    document.documentElement.lang = language;
    document.title = t("app.title");
  }, [language, t]);
  useEffect(() => {
    client.desktop?.settings().then(
      ({ language: saved }) => {
        if (LANGUAGE_IDS.includes(saved)) setting.write(saved);
      },
      (error: unknown) =>
        console.error("Could not read the desktop language setting.", error),
    );
  }, []);
}
