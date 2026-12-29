import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import { api } from "../client/platform";
import { storedSetting } from "../settings/storedSetting";
import { isLanguage, translator, type Translate } from "./catalog";

const setting = storedSetting("epsilon-reviewer.language");
const DEFAULT_LANGUAGE = "ja";

export interface LanguageState {
  language: string;
  /** Intl の書式に使うロケール（言語の id と同じ）。 */
  locale: string;
  t: Translate;
  /** 言語を切り替える。デスクトップ版は設定に保存してから切り替え、保存に失敗したら Promise を reject する。 */
  setLanguage(id: string): Promise<void>;
}

const Context = createContext<LanguageState | null>(null);

/** この端末に残した言語。残していないとき、今は無い言語のときは既定の言語。 */
function storedLanguage(): string {
  const value = setting.read();
  return value !== null && isLanguage(value) ? value : DEFAULT_LANGUAGE;
}

export function LanguageProvider({ children }: { children: ReactNode }) {
  const [language, setCurrent] = useState(storedLanguage);
  useEffect(() => {
    const desktop = api.desktop;
    if (desktop === null) return;
    let active = true;
    desktop.settings().then(
      (settings) => {
        if (active && isLanguage(settings.language))
          setCurrent(settings.language);
      },
      (error: unknown) =>
        console.error("Could not read the desktop language setting.", error),
    );
    return () => {
      active = false;
    };
  }, []);
  useEffect(() => {
    setting.write(language);
    document.documentElement.lang = language;
    document.title = translator(language)("app.title");
  }, [language]);
  const setLanguage = useCallback(async (id: string) => {
    if (api.desktop !== null) await api.desktop.setLanguage(id);
    setCurrent(id);
  }, []);
  const value = useMemo(
    () => ({
      language,
      locale: language,
      t: translator(language),
      setLanguage,
    }),
    [language, setLanguage],
  );
  return <Context value={value}>{children}</Context>;
}

export function useLanguage(): LanguageState {
  const value = useContext(Context);
  if (value === null)
    throw new Error("useLanguage must be used inside LanguageProvider.");
  return value;
}
