import type { ScenarioWarning } from "@epsilon-reviewer/protocol/scenario";
import { AlertTriangle, ChevronDown, X } from "lucide-react";
import { useRef } from "react";
import { seatName } from "../../language/format";
import { useLanguage } from "../../language/useLanguage";
import { useReplay } from "../ReplayContext.ts";
import { usePlayerName } from "../usePlayerName.ts";

/** 警告の文言のキーの後ろ。振聴は今の原因で、槓ドラは種類だけで、ほかはなったか外れたかで分ける。 */
function messageOf({ kind, gained, furiten }: ScenarioWarning) {
  switch (kind) {
    case "kan_dora_delay":
      return kind;
    case "furiten":
      return furiten ? (`furiten_${furiten}` as const) : "furiten_lost";
    default:
      return `${kind}_${gained ? "gained" : "lost"}` as const;
  }
}

/** 変更のために元の局面から変わった状況の一覧。詳しい文は、ボタンで開くダイアログに出す。 */
export function ScenarioWarnings() {
  const { t } = useLanguage();
  const nameOf = usePlayerName();
  const { playback, scenario } = useReplay();
  const dialog = useRef<HTMLDialogElement>(null);
  const title = t("scenario.warningsTitle");
  const items = scenario.warnings.map((warning) => {
    const message = messageOf(warning);
    const owner =
      warning.seat === undefined
        ? undefined
        : {
            name: nameOf(warning.seat),
            seat: seatName(warning.seat, playback.round, t),
          };
    const summary = t(`scenario.warningShort.${message}`);
    return {
      key: `${message}:${warning.seat}`,
      summary: owner
        ? t("scenario.warningOwner", { seat: owner.seat, warning: summary })
        : summary,
      detail: t(`scenario.warning.${message}`, owner),
    };
  });
  if (items.length === 0) return null;
  const close = () => dialog.current!.close();
  return (
    <div className="em-scenario-warnings">
      <ul role="status" aria-label={title}>
        {items.map(({ key, summary }) => (
          <li key={key}>
            <AlertTriangle aria-hidden="true" />
            <span>{summary}</span>
          </li>
        ))}
      </ul>
      <button
        type="button"
        aria-haspopup="dialog"
        onClick={() => dialog.current!.showModal()}
      >
        {t("scenario.warningDetails")}
        <ChevronDown aria-hidden="true" />
      </button>
      <dialog
        className="em-warning-details"
        ref={dialog}
        aria-label={title}
        onClick={(event) => {
          if (event.target === event.currentTarget) close();
        }}
      >
        <div>
          <header>
            {title}
            <button
              type="button"
              aria-label={t("common.close")}
              onClick={close}
            >
              <X aria-hidden="true" />
            </button>
          </header>
          <ul>
            {items.map(({ key, summary, detail }) => (
              <li key={key}>
                <strong>{summary}</strong>
                <div>{detail}</div>
              </li>
            ))}
          </ul>
        </div>
      </dialog>
    </div>
  );
}
