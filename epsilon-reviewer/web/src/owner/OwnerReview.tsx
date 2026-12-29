import type { ResultDocument } from "@epsilon-reviewer/protocol/result";
import { useState } from "react";
import { client } from "../client/platform";
import { useLanguage } from "../language/useLanguage";
import { canEvaluateScenario } from "../model/catalog.ts";
import type { Models } from "../model/useModels.ts";
import { ReviewView } from "../replay/ReviewView";
import { ShareDialog } from "../sharing/ShareDialog";

/** 自分の解析結果の画面。共有は Web 版だけで使える。 */
export function OwnerReview({
  document,
  seat,
  models: { catalog },
  onBack,
}: {
  document: ResultDocument;
  seat: number;
  models: Models;
  onBack: () => void;
}) {
  const { t } = useLanguage();
  const [sharing, setSharing] = useState(false);
  const { resultId, model } = document;
  const evaluable =
    catalog.status === "ready" && canEvaluateScenario(catalog.value, model);
  return (
    <>
      <ReviewView
        document={document}
        initialSeat={seat}
        evaluate={
          evaluable
            ? (query, signal) =>
                client.send("scenario", { resultId, ...query }, { signal })
            : null
        }
        onShare={client.desktop ? null : () => setSharing(true)}
        back={{ label: t("replay.home"), leave: onBack }}
      />
      {sharing && (
        <ShareDialog result={document} onClose={() => setSharing(false)} />
      )}
    </>
  );
}
