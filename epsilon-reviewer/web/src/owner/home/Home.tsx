import type {
  HistoryEntry,
  HistoryList as History,
  ImportedRecord,
} from "@epsilon-reviewer/protocol/model";
import type { ResultDocument } from "@epsilon-reviewer/protocol/result";
import { useState } from "react";
import { client } from "../../client/platform";
import type { MessageKey } from "../../language/catalog.ts";
import { modelKey } from "../../model/catalog.ts";
import type { Models } from "../../model/useModels.ts";
import { ShareDialog } from "../../sharing/ShareDialog";
import { Toast } from "../../ui/Toast";
import type { Resource } from "../../ui/useResource.ts";
import type { Task } from "../../ui/useTask.ts";
import { DeleteDialog } from "./DeleteDialog";
import type { HistoryAction } from "./HistoryCard";
import { HistoryList } from "./HistoryList";
import { ImportCard } from "./ImportCard";

/** 始めの画面。牌譜を取り込む欄と、解析の履歴を並べる。 */
export function Home({
  models,
  history,
  task,
  onImported,
  onOpened,
}: {
  models: Models;
  history: Resource<History>;
  task: Task;
  onImported: (record: ImportedRecord) => void;
  onOpened: (document: ResultDocument) => void;
}) {
  const [toast, setToast] = useState<MessageKey | null>(null);
  const [dialog, setDialog] = useState<{
    readonly name: "share" | "delete";
    readonly entry: HistoryEntry;
  } | null>(null);
  const closeDialog = () => setDialog(null);
  const act = (action: HistoryAction, entry: HistoryEntry) => {
    const { resultId } = entry;
    switch (action) {
      case "open":
        return task.run(() => client.send("result", { resultId }), onOpened);
      case "export":
        return task.run(
          () => client.exportResult(resultId),
          (outcome) => {
            if (outcome !== "cancelled") setToast(`history.${outcome}`);
          },
        );
      case "reanalyse":
        return task.run(
          () => client.send("importStored", { resultId }),
          (record) => {
            models.select(modelKey(entry.model));
            onImported(record);
          },
        );
      case "share":
      case "delete":
        return setDialog({ name: action, entry });
    }
  };
  return (
    <div className="home-layout">
      <ImportCard
        busy={task.busy}
        models={models}
        onImport={(load) => task.run(load, onImported)}
      />
      <HistoryList history={history} busy={task.busy} onAction={act} />
      {toast && <Toast message={toast} onExpire={() => setToast(null)} />}
      {dialog?.name === "share" && (
        <ShareDialog result={dialog.entry} onClose={closeDialog} />
      )}
      {dialog?.name === "delete" && (
        <DeleteDialog
          resultId={dialog.entry.resultId}
          onClose={closeDialog}
          onDeleted={() => {
            closeDialog();
            setToast("history.deleted");
            history.reload();
          }}
        />
      )}
    </div>
  );
}
