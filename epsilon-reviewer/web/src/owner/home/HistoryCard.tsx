import type { HistoryEntry } from "@epsilon-reviewer/protocol/model";
import {
  Download,
  FolderOpen,
  MoreHorizontal,
  RefreshCw,
  Share2,
  Trash2,
} from "lucide-react";
import { useRef, useState } from "react";
import { client } from "../../client/platform";
import { modelLabel, playerName } from "../../language/format.ts";
import { useLanguage } from "../../language/useLanguage";
import { useDismiss } from "../../ui/useDismiss.ts";

const MENU = [
  { action: "share", icon: Share2, label: "share.title" },
  { action: "export", icon: Download, label: "history.export" },
  { action: "reanalyse", icon: RefreshCw, label: "history.reanalyse" },
  { action: "delete", icon: Trash2, label: "history.delete" },
] as const;

/** 履歴の解析 1 つにできる操作。 */
export type HistoryAction = "open" | (typeof MENU)[number]["action"];

const DATE_FORMAT: Intl.DateTimeFormatOptions = {
  month: "numeric",
  day: "numeric",
  hour: "2-digit",
  minute: "2-digit",
};

/** 履歴の解析 1 つ。対局者は、最終の点数の高い順に並べる。 */
export function HistoryCard({
  entry: { createdAt, record, model },
  busy,
  onAction,
}: {
  entry: HistoryEntry;
  busy: boolean;
  onAction: (action: HistoryAction) => void;
}) {
  const { t, language } = useLanguage();
  const source = t(`source.${record.source}`);
  const players = record.names
    .map((name, seat) => ({
      seat,
      name: playerName(name, seat, t),
      points: record.finalScores[seat]!,
    }))
    .sort((a, b) => b.points - a.points);
  return (
    <article className="history-card">
      <div className="history-card-top">
        <div>
          <strong className="source-label">{source}</strong>
          <span className="history-date">
            {t("history.analysedAt", {
              date: new Date(createdAt).toLocaleString(language, DATE_FORMAT),
            })}
          </span>
          <p className="history-model">{modelLabel(model)}</p>
        </div>
        <HistoryMenu source={source} busy={busy} onAction={onAction} />
      </div>
      <div className="history-card-bottom">
        <div className="history-scores">
          <span className="score-caption">{t("history.finalScores")}</span>
          <dl>
            {players.map(({ seat, name, points }) => (
              <div key={seat}>
                <dt>{name}</dt>
                <dd>
                  {points.toLocaleString(language)}
                  <small>{t("common.points")}</small>
                </dd>
              </div>
            ))}
          </dl>
        </div>
        <button
          className="button open-button"
          disabled={busy}
          onClick={() => onAction("open")}
          aria-label={t("history.open", { source })}
        >
          <FolderOpen />
          <span>{t("common.open")}</span>
        </button>
      </div>
    </article>
  );
}

/** 解析の「…」のメニュー。共有は Web 版だけに出す。 */
function HistoryMenu({
  source,
  busy,
  onAction,
}: {
  source: string;
  busy: boolean;
  onAction: (action: HistoryAction) => void;
}) {
  const { t } = useLanguage();
  const [open, setOpen] = useState(false);
  const menu = useRef<HTMLDetailsElement>(null);
  const trigger = useRef<HTMLElement>(null);
  const close = () => {
    setOpen(false);
    trigger.current!.focus();
  };
  useDismiss(
    open,
    (target) => menu.current!.contains(target),
    () => setOpen(false),
    close,
  );
  return (
    <details className="history-menu" open={open} ref={menu}>
      <summary
        className="icon-button"
        aria-label={t("history.actions", { source })}
        ref={trigger}
        onClick={(event) => {
          event.preventDefault();
          setOpen(!open);
        }}
      >
        <MoreHorizontal />
      </summary>
      <div className="floating-menu">
        {MENU.filter(({ action }) => action !== "share" || !client.desktop).map(
          ({ action, icon: Icon, label }) => (
            <button
              key={action}
              className={action === "delete" ? "danger-text" : undefined}
              disabled={busy}
              onClick={() => {
                close();
                onAction(action);
              }}
            >
              <Icon />
              {t(label)}
            </button>
          ),
        )}
      </div>
    </details>
  );
}
