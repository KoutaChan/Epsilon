import type {
  HistoryEntry,
  HistoryList as History,
} from "@epsilon-reviewer/protocol/model";
import {
  CircleAlert,
  FolderOpen,
  LoaderCircle,
  RefreshCw,
  Search,
} from "lucide-react";
import { useState } from "react";
import { client } from "../../client/platform";
import { errorText, modelLabel } from "../../language/format.ts";
import { useLanguage } from "../../language/useLanguage";
import type { Resource } from "../../ui/useResource.ts";
import { HistoryCard, type HistoryAction } from "./HistoryCard";

/** 解析の履歴。牌譜の種類・対局者名・モデル名のどれかに、検索の語を含む解析だけを並べる。 */
export function HistoryList({
  history,
  busy,
  onAction,
}: {
  history: Resource<History>;
  busy: boolean;
  onAction: (action: HistoryAction, entry: HistoryEntry) => void;
}) {
  const { t, language } = useLanguage();
  const [search, setSearch] = useState("");
  const entries = history.status === "ready" ? history.value.results : [];
  const query = search.toLocaleLowerCase(language);
  const shown = entries.filter(({ record: { source, names }, model }) =>
    [source, t(`source.${source}`), ...names, modelLabel(model)]
      .join(" ")
      .toLocaleLowerCase(language)
      .includes(query),
  );
  const loading = history.status === "loading";
  return (
    <section className="history-section">
      <div className="history-heading">
        <div>
          <h2>
            {t("history.title")}{" "}
            <span>{history.status === "ready" && entries.length}</span>
          </h2>
          <p>{t(client.desktop ? "history.local" : "history.browser")}</p>
        </div>
        <button
          className="icon-button"
          aria-label={t("history.refresh")}
          disabled={loading}
          onClick={history.reload}
        >
          <RefreshCw className={loading ? "spin" : ""} />
        </button>
      </div>
      <label className="search-field">
        <Search />
        <input
          type="search"
          placeholder={t("history.searchPlaceholder")}
          value={search}
          onChange={(event) => setSearch(event.target.value)}
          aria-label={t("history.search")}
        />
      </label>
      {loading && (
        <div className="empty-state" role="status">
          <LoaderCircle className="spin" />
          <p>{t("history.loading")}</p>
        </div>
      )}
      {history.status === "error" && (
        <div className="empty-state error" role="alert">
          <CircleAlert />
          <p>{errorText(history.error, t)}</p>
          <button className="button" onClick={history.reload}>
            {t("common.retry")}
          </button>
        </div>
      )}
      {history.status === "ready" && shown.length === 0 && (
        <div className="empty-state">
          <FolderOpen />
          <h3>{t(search ? "history.noMatches" : "history.empty")}</h3>
          <p>{t(search ? "history.searchHint" : "history.emptyHint")}</p>
        </div>
      )}
      {shown.length > 0 && (
        <div className="history-list">
          {shown.map((entry) => (
            <HistoryCard
              key={entry.resultId}
              entry={entry}
              busy={busy}
              onAction={(action) => onAction(action, entry)}
            />
          ))}
        </div>
      )}
    </section>
  );
}
