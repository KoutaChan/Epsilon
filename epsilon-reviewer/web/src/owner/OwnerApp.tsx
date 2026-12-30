import type { ImportedRecord } from "@epsilon-reviewer/protocol/model";
import type { ResultDocument } from "@epsilon-reviewer/protocol/result";
import { useState } from "react";
import { client } from "../client/platform";
import { useModels } from "../model/useModels.ts";
import { ErrorBanner } from "../ui/ErrorBanner";
import { useResource } from "../ui/useResource.ts";
import { useTask } from "../ui/useTask.ts";
import { AnalysisProgress, type Analysis } from "./analysis/AnalysisProgress";
import { ConfirmAnalysis } from "./analysis/ConfirmAnalysis";
import { AppHeader } from "./AppHeader";
import { Home } from "./home/Home";
import { OwnerReview } from "./OwnerReview";

type Screen =
  | { readonly name: "home" }
  | { readonly name: "confirm"; readonly imported: ImportedRecord }
  | { readonly name: "progress"; readonly analysis: Analysis }
  | {
      readonly name: "review";
      readonly document: ResultDocument;
      readonly seat: number;
    };

const HOME: Screen = { name: "home" };

/**
 * 牌譜を解析する人の画面。取り込み・確認・解析中・解析結果の 4 つを切り替える。URL は使わないので、読み込み直すと
 * 始めの画面へ戻る。
 */
export function OwnerApp() {
  const [screen, setScreen] = useState(HOME);
  const models = useModels();
  const history = useResource(
    (signal) => client.send("history", {}, { signal }),
    [],
  );
  const task = useTask();
  const goHome = () => {
    setScreen(HOME);
    task.clearError();
  };
  const openReview = (document: ResultDocument, seat: number) =>
    setScreen({ name: "review", document, seat });

  if (screen.name === "review")
    return (
      <OwnerReview
        key={screen.document.resultId}
        document={screen.document}
        seat={screen.seat}
        models={models}
        onBack={goHome}
      />
    );
  return (
    <div className="app-shell">
      <AppHeader
        busy={task.busy}
        onRestarted={() => {
          // 取り込んだ牌譜は、起動し直すと消える。
          goHome();
          models.catalog.reload();
          history.reload();
        }}
      />
      <main className="app-main">
        {task.error !== null && (
          <ErrorBanner error={task.error} onClose={task.clearError} />
        )}
        {screen.name === "home" && (
          <Home
            models={models}
            history={history}
            task={task}
            onImported={(imported) => setScreen({ name: "confirm", imported })}
            onOpened={(document) => openReview(document, 0)}
          />
        )}
        {screen.name === "confirm" && (
          <ConfirmAnalysis
            record={screen.imported.record}
            models={models}
            busy={task.busy}
            onBack={() => {
              const { recordId } = screen.imported;
              goHome();
              task.run(() => client.send("discardRecord", { recordId }));
            }}
            onStart={(model, seat) => {
              const { recordId, record } = screen.imported;
              const { modelId, revision } = model;
              task.run(
                () =>
                  client.send("startAnalysis", { recordId, modelId, revision }),
                ({ jobId }) =>
                  setScreen({
                    name: "progress",
                    analysis: { jobId, model, record, seat },
                  }),
              );
            }}
          />
        )}
        {screen.name === "progress" && (
          <AnalysisProgress
            analysis={screen.analysis}
            onComplete={(document) => {
              openReview(document, screen.analysis.seat);
              history.reload();
            }}
            onBack={() => {
              goHome();
              history.reload();
            }}
          />
        )}
      </main>
    </div>
  );
}
