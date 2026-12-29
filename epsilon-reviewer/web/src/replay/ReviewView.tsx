import { ArrowLeft, CircleAlert, LoaderCircle } from "lucide-react";
import { lazy, Suspense, useMemo } from "react";
import { useLanguage } from "../language/useLanguage";
import { readGame } from "./document/readGame.ts";
import { ReviewFormatError } from "./document/shape.ts";
import type { Game } from "./document/types.ts";
import type { ReviewEntryProps } from "./reviewEntry.ts";

const Replay = lazy(() =>
  import("./Replay").then((module) => ({ default: module.Replay })),
);

/** 解析結果の画面。文書を読めなければ、読めない所を示す。 */
export function ReviewView({
  document,
  initialSeat,
  scenario,
  onShare,
  back,
  onBack,
}: ReviewEntryProps) {
  const { t } = useLanguage();
  const game = useMemo(() => read(document), [document]);
  const backLabel = t(back === "history" ? "replay.home" : "common.home");
  if (game instanceof ReviewFormatError)
    return (
      <div className="replay-loading" role="alert">
        <CircleAlert aria-hidden="true" />
        <span>
          {t("errors.invalid_result")} {game.message}
        </span>
        <button className="button" onClick={onBack}>
          <ArrowLeft aria-hidden="true" />
          {backLabel}
        </button>
      </div>
    );
  return (
    <Suspense
      fallback={
        <div className="replay-loading" role="status">
          <LoaderCircle className="spin" aria-hidden="true" />
          {t("replay.loading")}
        </div>
      }
    >
      <Replay
        game={game}
        initialSeat={initialSeat}
        client={scenario}
        onShare={onShare}
        back={{ label: backLabel, leave: onBack }}
      />
    </Suspense>
  );
}

function read(document: unknown): Game | ReviewFormatError {
  try {
    return readGame(document);
  } catch (error) {
    if (!(error instanceof ReviewFormatError)) throw error;
    console.error("The analysis result cannot be read.", error.message);
    return error;
  }
}
