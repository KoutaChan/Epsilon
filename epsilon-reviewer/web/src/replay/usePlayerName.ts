import { playerName } from "../language/format";
import { useLanguage } from "../language/useLanguage";
import { useSetting } from "../settings/deviceSetting.ts";
import { playerNames } from "../settings/settings.ts";
import { useReplay } from "./ReplayContext.ts";

/** 席の対局者を呼ぶ名前を返す関数。名前を隠しているときと、名前の無い席では「プレイヤー n」と呼ぶ。 */
export function usePlayerName(): (seat: number) => string {
  const { t } = useLanguage();
  const { game } = useReplay().playback;
  const [names] = useSetting(playerNames);
  return (seat) =>
    playerName(names === "hidden" ? "" : game.names[seat]!, seat, t);
}
