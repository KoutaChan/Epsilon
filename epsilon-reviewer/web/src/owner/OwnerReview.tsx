import type { ResultDocument } from "@epsilon-reviewer/protocol/result";
import { useState } from "react";
import { client } from "../client/platform";
import { useLanguage } from "../language/useLanguage";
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
  const { resultId } = document;
  return (
    <>
      <ReviewView
        document={document}
        initialSeat={seat}
        catalog={catalog.status === "ready" ? catalog.value : null}
        evaluate={(query, signal) =>
          client.send("scenario", { resultId, ...query }, { signal })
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
